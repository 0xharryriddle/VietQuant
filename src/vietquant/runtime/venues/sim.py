"""Simulated venue: fills orders against the market data the runtime delivers.

One venue, two matching models chosen **per instrument** by what data it has:

**Bars** (an instrument with no tick price yet).  Exactly the bar engine's model, by reusing
:class:`~vietquant.backtest.execution.BarExecutionModel`: an order is first eligible on the
next bar after it was submitted (``submit_ts + latency_ns < bar.ts``); market orders fill at
the bar open (plus ``slippage``), limit orders when the bar's range reaches the limit
(``min(open, limit)`` for buys), participation caps and FOK as in the engine, IOC/FOK orders
lapse after the bar that could have filled them, and so do DAY orders on daily bars; on intraday
bars a DAY order lives until its trading day ends, by the engine's rule
(:func:`~vietquant.backtest.venue.day_order_end`).  Fills are stamped with the bar's
close time.  Eligible orders of one timestamp run position-reducing first, then by creation
order.  ``ATO`` fills at the bar open and ``ATC`` at the bar close (daily-bar approximation of
the auctions).

The venue's rules apply as in the engine, through the same
:class:`~vietquant.backtest.venue.SymbolClock` (``rules_of`` may return a
:class:`~vietquant.markets.rulebook.Rulebook`, resolved by the bar date): fill windows (a
non-trading day does not fill; for intraday bars only CONTINUOUS phases do, ATO/ATC in their
auction windows), the one-time order check (lot, cap, tick grid, daily band around the previous
close, the wide band on a return after ``wide_band_after_days`` missed days), ceiling/floor locks
(a bar with open = high = low = close at the limit fills no buys / no sells), T+n settlement (a
sell of unsettled shares is rejected), no shorting where the rules forbid it, and fees with the
rules of the bar date.  A venue whose calendar has no sessions is always open.  ``max_leverage``
is checked on a requirement that counts margined rules (futures) at ``margin`` x notional, like
the engine.  Deliberate differences: the engine *rounds* an order to lots and ticks at entry
(``rounding="round"``) while here the risk engine rejects a non-conforming order before it
reaches the venue, so strategies size through ``Instrument`` lots and ticks; the risk engine also
checks settlement when the order is *sent* (the engine and this venue check at the fill), so a
sell sent on T+1 for the T+2 bar is refused by the runtime but would fill in the engine; there
are no corporate actions or universe; and on account ruin (equity <= 0) the engine cancels
everything and stops, while the runtime keeps running and merely stops calling the bar strategy.
``tests/test_runtime_parity.py`` pins the rest.

**Ticks** (trades, quotes, book events).  An order reaches the venue ``latency_ns`` after it
was submitted (on the exchange clock by default, see "Matching clock" below; it is evaluated
against the book as of just before the first event stamped at that instant) and is acknowledged
(ACCEPTED) then:

* *market*: takes liquidity at the best opposing prices.  With book depth it walks levels;
  with quotes it takes the top level (limited to its displayed size when
  ``respect_top_size``, the remainder waiting for the next update); on a trade-only feed it
  fills at the last trade price.  Without any price it waits for the first one.
* *limit*: marketable at arrival -> takes liquidity like a market order up to the limit
  (price improvement included), the remainder rests.  Otherwise it rests with a *queue
  position*: ``queue="back"`` assumes everything displayed at its price is ahead (the order
  joins the back; zero if it improves the best price), ``queue="front"`` assumes nothing is.
  A trade strictly through the limit fills the whole remainder at the limit (maker); a trade
  at the limit first consumes the queue ahead, then fills the order with what is left of the
  trade size; a quote showing a smaller size at the limit shrinks the queue to that size; a
  quote that crosses the limit fills (maker, at the limit).
* ``ATO`` / ``ATC``: auction orders fill, in full, at the first trade print in continuous
  trading (ATO) or after the closing auction (ATC), per the market's calendar; they expire
  if the day ends first.  Markets without these order types reject them.
* IOC cancels what is left after the arrival match; FOK needs the displayed liquidity at
  arrival to cover the whole order.  DAY orders expire on a ``StatusEvent`` of ``CLOSED``;
  matching pauses while an instrument is ``HALTED`` and on a date its rulebook suspends.  A
  suspension after which the book never trades again rejects its orders.

A feed with both quotes and depth (a venue's best bid/offer channel beside a slower depth
channel) keeps one book: the newer of the two, by ``ts_event``, holds the touch.  A quote
removes the depth levels through its prices and sets the touch sizes; a depth update older
than the last quote is applied behind that quote.  Matching, queue sizes and the post-only
check therefore read the same prices, and a stale depth level never fills.

Matching clock (tick path).  ``match_clock="exchange"`` (the default) matches on the exchange's
clock, like :mod:`vietquant.hft`: an order sent at local time ``t`` with entry latency ``e``
reaches the exchange at ``X = t + e + clock_offset_ns`` (``clock_offset_ns`` = exchange clock
minus local clock) and joins the book, with its queue position, when the venue processes the
first market event of its instrument with ``ts_event >= X``, before applying that event.  An
order is never filled by an event with ``ts_event < X`` even if that event is delivered later
(a feed that lags the exchange).  A cancel or modify takes effect the same way at its own
``Xc``; until then the order stays fillable by earlier events.  If no such event arrives, the
request takes effect at the local time ``t + e + lag`` where ``lag`` is the largest receive delay
(``ts_init - ts_event + clock_offset_ns``) among the instrument's last 1,000 events, so
acknowledgements keep flowing in a quiet market.  A report about a change that happened at
exchange time ``Xs`` (ack at ``X``, fill at the triggering event's ``ts_event``, cancel at
``Xc``) carries ``ts_event = Xs`` and is delivered at ``max(now, Xs - clock_offset_ns +
response latency)``: never before the venue could know it.  ``match_clock="arrival"`` matches on
the local arrival clock (``ts_init``) as older versions did; on a lagging feed that lets a
strategy trade against exchange events that happened before its order could have arrived.
Bar events have ``ts_event == ts_init`` and are not affected.  ``feed_lag()`` reports each
instrument's receive-delay statistics (count, min, median, p99, negative count).

A print and the book change it caused carry one exchange stamp (a block time) but arrive as
separate messages in either order; :mod:`vietquant.hft` puts each print of a block before the
first change of its price that its volume can explain.  The venue matches every print of the
block first: a depth change, quote or snapshot that alters the displayed size at a price where one
of its limit orders queues is held back until the block ends, with every change that arrives after
it (a queue the prints exactly emptied does not fill the order).  The two agree on blocks with one
change per price or its end state, which is what the adapters record.  On a feed that sends the
level after each match (a book built from orders) the venue still matches all prints first, and a
probability queue then reads the changes that follow as cancellations.  The block
ends at an event of the instrument with another ``ts_event``, at a status change, when a request
(arrival, cancel, amendment) reaches the exchange, at the end of the data, or ``50 ms`` of local
time after the change was held, whichever comes first; the held changes then apply in arrival
order, each at its own exchange time, so a fill they cause is reported no sooner than the block
ends.  A print is always matched as it comes, so one that arrives after an event of a later
block is counted twice (the tick simulator, which reads the whole tape, puts it back).

Pluggable models (tick path).  ``queue`` takes ``"back"`` (risk-averse, the default), ``"front"``
or any :func:`vietquant.hft.queue.make_queue` spec (``"risk_averse"``, ``"front"``, ``"strict"``,
``"prob"``, ``{"model": "prob", "fn": "power2", "n": 2}`` or a ``QueueModel``); the queue models
run on sizes divided by ``queue_unit`` (default per instrument: ``min(1, lot_size)``, so a
fractional crypto lot counts the queue in lots and share markets keep 1; finer sizes round to
the unit).
``latency`` takes a :mod:`vietquant.hft.latency` model (or ``{"model": "constant" | "intp" |
"cubic", ...}``) answering separately for *entry* (how long a new / cancel / modify request
takes to reach the matching engine; a negative value rejects the request after ``-entry``) and
*response* (how long an acknowledgement, fill or cancel confirmation takes to reach the
runtime; the event keeps the exchange time in ``ts_event`` and carries the delivery time in
``ts_init``; one order's responses never overtake each other).  ``latency_ns`` /
``response_latency_ns`` are the constant shorthand.  A cancel that reaches the engine after a
fill finds the order done (the race is real: the runtime may still see the order working).
``consume_liquidity=True`` removes what the venue's own taker fills take from the displayed
size until the next book update, so two own orders cannot both take the same displayed size.
``retain_orders`` bounds the finished orders the venue remembers, oldest forgotten first; a
cancel of a forgotten order is ignored like one of a finished order.
Conditional orders: an emulated stop released after ``stop_latency_ns`` (tick path); a
triggered exit (stop / take-profit / reduce-only / contingent child) selling shares that are
not yet settled (T+n) stays pending, trimmed to the settled quantity, until it can be sold; a
plain sell of unsettled shares is rejected.

Order boards, hedging, faults, baskets (bar path; see :mod:`vietquant.backtest.boards`): ``boards``
enables ``PLO`` and ``NEGOTIATED`` orders and the odd-lot board, ``oms="hedging"`` keeps long and
short legs (``reduce_only`` closes the matching one; leverage sees both legs), ``reject_prob`` /
``reject_seed`` refuse a seeded share of orders when they reach the venue, and legs of an
all-or-none basket (``OrderSpec.basket``) fill together on one bar or not at all, checked on a copy
of the ledger first (``baskets()`` reports them).  PLO and negotiated orders are rejected on
instruments that have tick data.

Not modelled: market impact on the book beyond the displayed size of one update, our own queue
priority among our orders, hidden liquidity.  Fees come from the market rules unless
``fee_model`` is given.  ``max_leverage`` / ``allow_short`` reproduce the bar engine's
per-fill risk rules (a violating fill rejects the whole order).
"""

from __future__ import annotations

import itertools
import random
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from decimal import Decimal
from typing import Any

from vietquant.adapters.base import OrderRequest
from vietquant.backtest import orders as ord_
from vietquant.backtest.boards import (
    SPECIAL_TYPES,
    BasketLeg,
    BasketReport,
    BoardRuntime,
    Boards,
    HedgeBook,
    basket_report,
    check_faults,
    rejected,
)
from vietquant.backtest.execution import (
    BarExecutionModel,
    LadderInstrument,
    TransientImpact,
    on_ladder,
)
from vietquant.backtest.orders import (
    BarOrder,
    BarPolicy,
    BasketLink,
    Cancel,
    ContingencyManager,
    OrderSpec,
    Reduce,
    Release,
)
from vietquant.backtest.venue import DAILY_GAP_NS, SymbolClock, day_order_end
from vietquant.core.domain import (
    NS_PER_SECOND,
    Bar,
    Contingency,
    ContingencyKind,
    Fill,
    Instrument,
    Liquidity,
    Order,
    OrderStatus,
    OrderType,
    Side,
    TimeInForce,
    from_ns,
)
from vietquant.markets.base import CONDITIONAL_ORDER_TYPES, MarketRules, Phase
from vietquant.markets.rulebook import Rulebook, halt_on, latest_rules, resumes_on, rules_on
from vietquant.runtime.accounting import Accounting
from vietquant.runtime.cache import OrderBook
from vietquant.runtime.clock import Clock
from vietquant.runtime.events import (
    WOULD_TAKE,
    BarEvent,
    BookDelta,
    BookSnapshot,
    Event,
    FillEvent,
    InstrumentStatus,
    LogEvent,
    OrderEvent,
    OrderState,
    QuoteTick,
    StatusEvent,
    TradeTick,
    split_instrument,
)

_ZERO = Decimal(0)
_AUCTION_TYPES = frozenset({"ATO", "ATC"})
_ATO_MISSED = frozenset({Phase.BREAK, Phase.CLOSING_AUCTION, Phase.POST_CLOSE, Phase.CLOSED})
_ATC_PRINT = frozenset({Phase.POST_CLOSE, Phase.CLOSED})
_LIQUIDITY = {Liquidity.MAKER: "maker", Liquidity.TAKER: "taker"}
_BAR_TYPES = {
    "market": OrderType.MARKET,
    "ATO": OrderType.AT_OPEN,
    "ATC": OrderType.AT_CLOSE,
    "MOK": OrderType.MARKET,
    "MAK": OrderType.MARKET,
    "MTL": OrderType.MTL,
    "PLO": OrderType.PLO,
    "NEGOTIATED": OrderType.NEGOTIATED,
    "limit": OrderType.LIMIT,
    "STOP": OrderType.STOP,
    "STOP_LIMIT": OrderType.STOP_LIMIT,
    "MIT": OrderType.MIT,
    "LIT": OrderType.LIT,
    "TRAILING_STOP": OrderType.TRAILING_STOP,
    "TRAILING_STOP_LIMIT": OrderType.TRAILING_STOP_LIMIT,
}
_KIND_ALIAS = {"MOK": "market", "MAK": "market"}  # market orders with FOK / IOC time in force
_LIMIT_KINDS = frozenset({"limit", "STOP_LIMIT", "LIT", "NEGOTIATED"})
_TRIGGER_KINDS = frozenset({"STOP", "STOP_LIMIT", "MIT", "LIT"})
_TRAIL_KINDS = frozenset({"TRAILING_STOP", "TRAILING_STOP_LIMIT"})
_BOARD_KINDS = frozenset({"PLO", "NEGOTIATED"})  # boards modelled on bar-fed instruments only
_STATE_OF = {
    OrderStatus.TRIGGERED: OrderState.TRIGGERED,
    OrderStatus.RELEASED: OrderState.RELEASED,
    OrderStatus.EMULATED: OrderState.EMULATED,
}
_TRIGGER_SOURCES = ("last", "bid_ask", "mid")
_MATCH_CLOCKS = ("exchange", "arrival")
_LAG_WARN_NS = 10 * NS_PER_SECOND  # a feed lag this large usually means a wrong host clock
_BLOCK_GRACE_NS = 50_000_000  # how long a held book change waits for its prints (see _Block)

FeeModel = Callable[[str, Side, Decimal, Decimal], Decimal]
RulesOf = Callable[[str], MarketRules | Rulebook]
_UNIT_NS = {
    "s": NS_PER_SECOND,
    "m": 60 * NS_PER_SECOND,
    "h": 3600 * NS_PER_SECOND,
    "d": 86_400 * NS_PER_SECOND,
    "w": 7 * 86_400 * NS_PER_SECOND,
}


def _interval_ns(interval: str) -> int:
    """Length of a bar interval such as ``"1m"`` or ``"1d"`` in nanoseconds."""
    count, unit = interval[:-1], interval[-1:]
    if unit not in _UNIT_NS or not count.isdigit():
        raise ValueError(f"unrecognised bar interval {interval!r} (use e.g. '1m', '1h', '1d')")
    return int(count) * _UNIT_NS[unit]


class RulesCost:
    """``CostModel`` over market rules: commission, sell tax and per-contract fees (the latest
    version of a rulebook; the venue prices bar fills with the version in force)."""

    def __init__(self, rules_of: RulesOf) -> None:
        self._rules_of = rules_of

    def fee(self, instrument: Instrument, side: Side, quantity: Decimal, price: Decimal) -> Decimal:
        rules = latest_rules(self._rules_of(f"{instrument.venue}:{instrument.symbol}"))
        return rules.fees.fee(side, quantity, price, rules.multiplier)


_LAG_WINDOW = 1000  # events the fallback bound of the exchange clock covers
_LAG_SAMPLES = 4096  # events the median and the 99th percentile are estimated from (exact below)


class FeedLag:
    """Receive-delay statistics of one instrument's tick feed.  The lag of an event is
    ``ts_init - (ts_event - offset)``: when it arrived minus when it happened, on the local clock.
    A negative lag means the local clock is behind the exchange's by more than the true delay.
    Keeps the run totals (count, minimum, negatives), a deterministic sample for the median and
    the 99th percentile, and the maximum of the last ``_LAG_WINDOW`` events (:attr:`bound`)."""

    __slots__ = ("_recent", "_rng", "_sample", "count", "minimum", "negative")

    def __init__(self) -> None:
        self.count = 0
        self.minimum = 0
        self.negative = 0
        self._recent: deque[tuple[int, int]] = deque()  # (index, lag), lags strictly decreasing
        self._sample: list[int] = []
        self._rng = random.Random(0)

    def add(self, lag: int) -> None:
        index = self.count
        self.count = index + 1
        if index == 0 or lag < self.minimum:
            self.minimum = lag
        if lag < 0:
            self.negative += 1
        recent = self._recent
        while recent and recent[-1][1] <= lag:
            recent.pop()
        recent.append((index, lag))
        if recent[0][0] <= index - _LAG_WINDOW:
            recent.popleft()
        sample = self._sample
        if index < _LAG_SAMPLES:
            sample.append(lag)
        else:
            slot = self._rng.randrange(index + 1)
            if slot < _LAG_SAMPLES:
                sample[slot] = lag

    @property
    def bound(self) -> int:
        """Largest lag of the last ``_LAG_WINDOW`` events, never below zero."""
        return max(0, self._recent[0][1]) if self._recent else 0

    def summary(self) -> dict[str, Any]:
        ordered = sorted(self._sample)
        n = len(ordered)
        if n == 0:
            return {"count": 0, "negative": 0, "min_ns": None, "median_ns": None, "p99_ns": None}
        median = ordered[n // 2] if n % 2 else (ordered[n // 2 - 1] + ordered[n // 2]) // 2
        rank = -((-99 * n) // 100)  # ceil(0.99 * n), nearest rank
        return {
            "count": self.count,
            "negative": self.negative,
            "min_ns": self.minimum,
            "median_ns": median,
            "p99_ns": ordered[rank - 1],
        }


class _QState:
    """Queue-model state of one resting order (the attributes the hft queue models use)."""

    __slots__ = ("cum_trade", "front", "front0")

    def __init__(self) -> None:
        self.front = 0.0
        self.cum_trade = 0.0
        self.front0 = 0.0


@dataclass(slots=True)
class _Order:
    request: OrderRequest
    seq: int
    ts_submit: int
    remaining: Decimal
    state: str = "inflight"  # inflight -> working -> done
    q: _QState | None = None  # tick path: queue-model state once resting
    entry_ns: int = 0  # request latency applied to this order (bar path: eligible after it)
    level_seen: Decimal = _ZERO  # displayed size at its price when the queue model last saw it
    last_delivery: int = 0
    stamped: int = 0  # latest ``ts_event`` of its order reports
    in_flight: deque[Event] | None = None  # reports on their way to the runtime, oldest first
    skip_resp: bool = False
    releasing: bool = False  # emulated stop waiting for stop_latency_ns
    settle_noted: bool = False
    venue_id: str = ""
    checked: bool = False  # bar path: the one-time venue check (lot, cap, tick, band) was done
    total: Decimal = _ZERO  # current total quantity (amended, sized by a parent, reduced by OUO)
    eff_kind: str = ""  # matching kind: the request's, or "market"/"limit" once triggered
    eff_price: Decimal | None = None
    spec: OrderSpec | None = None
    bo: BarOrder | None = None  # conditional / extended order state (None for a plain order)
    held: bool = False  # contingent child waiting for its parent
    ready: int = 0  # bar path: eligible at a bar with ``ready + latency < bar ts``
    day_end: int | None = None  # bar path, intraday DAY order: when its trading day ends
    trail_since: int = 0
    cap: Decimal | None = None  # released before it arrived: size cap from the parent's fill
    label: OrderState = OrderState.ACCEPTED  # what the venue last reported for the order
    emulated: bool = False
    triggered: bool = False  # tick path: trigger met
    nominal: Decimal = _ZERO
    shown_price: Decimal | None = None  # the price reported to the OMS (follows amendments)
    cond: ord_.CondState = field(default_factory=ord_.CondState)
    x_arrive: int = 0  # exchange-clock mode: exchange time it reached the book (0 = unguarded)

    def __post_init__(self) -> None:
        self.total = self.nominal = self.remaining
        self.eff_kind = _KIND_ALIAS.get(self.request.order_type, self.request.order_type)
        self.eff_price = self.shown_price = self.request.price
        self.spec = getattr(self.request, "spec", None)
        self.ready = self.ts_submit
        self.trail_since = self.ts_submit + 1

    @property
    def instrument(self) -> str:
        return self.request.instrument

    @property
    def kind(self) -> str:
        return self.eff_kind

    @property
    def price(self) -> Decimal | None:
        return self.eff_price


class _Block:
    """The events of one instrument that share one exchange stamp (an exchange block).

    An exchange stamps a print and the book change it caused with one time but delivers them as
    separate messages, so which reaches the venue first depends on the network.  The venue
    matches every print of a block first: a change of the displayed size where one of its orders
    queues, and every change after it, waits in ``items`` until the block ends, while the prints
    are applied as they arrive (``hft.data._trades_first`` orders a tape the same way when the
    block has one change per price or its end state)."""

    __slots__ = ("due", "items", "ts")

    def __init__(self, ts: int) -> None:
        self.ts = ts
        # held events in arrival order: (handler, event)
        self.items: list[tuple[Callable[[Any], None], Event]] = []
        self.due = 0  # local time the oldest held event is applied at the latest


class _Pending:
    """A request (arrival, cancel, modify) waiting for the exchange clock to reach ``x``."""

    __slots__ = ("alarm", "fn", "seq", "x")

    def __init__(self, x: int, seq: int, fn: Callable[[], None], alarm: str) -> None:
        self.x, self.seq, self.fn, self.alarm = x, seq, fn, alarm


def _venue_date(book: Rulebook, ts: int) -> date:
    return from_ns(ts).astimezone(book.latest.rules.calendar.tz).date()


class _Market:
    """Tick-level state of one instrument."""

    __slots__ = ("ask", "ask_size", "bid", "bid_size", "depth", "last", "quote_ts", "status")

    def __init__(self) -> None:
        self.bid: Decimal | None = None
        self.bid_size = _ZERO
        self.ask: Decimal | None = None
        self.ask_size = _ZERO
        self.last: Decimal | None = None
        self.depth: OrderBook | None = None
        self.status = InstrumentStatus.TRADING
        self.quote_ts = -1  # ts_event of the last quote; -1 = none yet

    @property
    def has_price(self) -> bool:
        return self.last is not None or self.bid is not None or self.ask is not None

    def sync_from_depth(self) -> None:
        assert self.depth is not None
        bid, ask = self.depth.best_bid(), self.depth.best_ask()
        self.bid, self.bid_size = (bid.price, bid.size) if bid else (None, _ZERO)
        self.ask, self.ask_size = (ask.price, ask.size) if ask else (None, _ZERO)

    def quote_onto_depth(self) -> None:
        """Make the depth agree with the (newer) quote: levels through it go, the touch takes
        the quoted size."""
        depth = self.depth
        assert depth is not None
        for book, touch, size, through in (
            (depth.bids, self.bid, self.bid_size, Decimal.__gt__),
            (depth.asks, self.ask, self.ask_size, Decimal.__lt__),
        ):
            if touch is None:
                continue
            for price in [p for p in book if through(p, touch)]:
                del book[price]
            if size > 0:
                book[touch] = size
            else:
                book.pop(touch, None)


class SimulatedVenue:
    """See the module docstring for the matching model."""

    name = "sim"

    def __init__(
        self,
        rules_of: RulesOf,
        *,
        latency_ns: int = 0,
        queue: str | dict | object = "back",
        respect_top_size: bool = True,
        bar_model: BarExecutionModel | None = None,
        fee_model: FeeModel | None = None,
        max_leverage: Decimal | None = None,
        allow_short: bool = True,
        id_prefix: str = "SIM",
        emulate_conditional: bool = True,
        policy: BarPolicy | None = None,
        trigger_source: str = "last",
        latency: object | dict | None = None,
        response_latency_ns: int = 0,
        queue_unit: Decimal | None = None,
        consume_liquidity: bool = False,
        stop_latency_ns: int = 0,
        boards: Boards | None = None,
        oms: str = "netting",
        reject_prob: float = 0.0,
        reject_seed: int = 0,
        retain_orders: int | None = None,
        match_clock: str = "exchange",
        clock_offset_ns: int = 0,
    ) -> None:
        for label, value in (
            ("latency_ns", latency_ns),
            ("response_latency_ns", response_latency_ns),
            ("stop_latency_ns", stop_latency_ns),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{label} must be a nonnegative integer")
        if max_leverage is not None and not max_leverage > 0:
            raise ValueError("max_leverage must be positive")
        if trigger_source not in _TRIGGER_SOURCES:
            raise ValueError(f"trigger_source must be one of {list(_TRIGGER_SOURCES)}")
        if queue_unit is not None and not queue_unit > 0:
            raise ValueError("queue_unit must be positive")
        if match_clock not in _MATCH_CLOCKS:
            raise ValueError(f"match_clock must be one of {list(_MATCH_CLOCKS)}")
        if isinstance(clock_offset_ns, bool) or not isinstance(clock_offset_ns, int):
            raise ValueError("clock_offset_ns must be an integer")
        check_faults(reject_prob, oms)
        if isinstance(reject_seed, bool) or not isinstance(reject_seed, int):
            raise ValueError("reject_seed must be an integer")
        if retain_orders is not None and (
            isinstance(retain_orders, bool)
            or not isinstance(retain_orders, int)
            or retain_orders < 1
        ):
            raise ValueError("retain_orders must be a positive integer or None")
        self._retain = retain_orders
        self._done: deque[str] = deque()
        if latency is not None and (latency_ns or response_latency_ns):
            raise ValueError("give either latency or latency_ns / response_latency_ns, not both")
        from vietquant.hft.queue import make_queue  # lazy: keeps ``import vietquant`` light

        if isinstance(queue, str) and queue not in ("back", "front"):
            queue = {"model": queue}
        self._queue = make_queue(queue)
        if self._queue.l3:
            raise ValueError("an L3 (market-by-order) queue model needs an order-level feed")
        self.queue = queue
        self._unit = None if queue_unit is None else Decimal(queue_unit)
        self._units: dict[str, Decimal] = {}
        self.match_clock = match_clock
        self.clock_offset_ns = clock_offset_ns
        self._exchange = match_clock == "exchange"
        self._lag: dict[str, FeedLag] = {}
        self._lag_warned: set[str] = set()
        self._bar_warned: set[str] = set()  # the bar model's notes already sent (_warn_bars)
        self._pending: dict[str, list[_Pending]] = {}
        self._blocks: dict[str, _Block] = {}
        self._block_alarms: set[str] = set()
        self._xs: int | None = None  # exchange time of the state change being processed
        self._reports_out = 0  # reports scheduled and not yet delivered
        self._reports_last = 0  # the latest time one of them is due
        self.consume_liquidity = bool(consume_liquidity)
        self.stop_latency_ns = stop_latency_ns
        self._latency: object | None = None
        self._entry_const: int | None = latency_ns
        self._resp_const: int | None = response_latency_ns
        if latency is not None:
            self._set_latency(latency)
        self.latency_ns = self._entry_const or 0
        self.emulate_conditional = emulate_conditional
        self.policy = policy or BarPolicy()
        self.trigger_source = trigger_source
        self._contingency: ContingencyManager[str] = ContingencyManager()
        self._rules_of = rules_of
        self.respect_top_size = respect_top_size
        self._bar_model = (
            bar_model.for_run()
            if bar_model is not None
            else BarExecutionModel(cost=RulesCost(rules_of))
        )
        self._default_bar_cost = bar_model is None
        self._boards = BoardRuntime(boards, self._bar_model)
        self._hedge = HedgeBook() if oms == "hedging" else None
        self.oms = oms
        self._reject_prob, self._reject_seed = float(reject_prob), reject_seed
        self._baskets: dict[str, list[_Order]] = {}
        self._basket_links: dict[str, BasketLink] = {}
        self._leg_fills: dict[str, list[tuple[Decimal, Decimal, Decimal]]] = {}
        self._fee_model = fee_model
        self.max_leverage = max_leverage
        self.allow_short = allow_short
        self._prefix = id_prefix
        self._sink: Callable[[Event], None] | None = None
        self._clock: Clock | None = None
        self._accounting: Accounting | None = None
        self._orders: dict[str, _Order] = {}
        self._by_instrument: dict[str, list[_Order]] = {}
        self._markets: dict[str, _Market] = {}
        self._reference: dict[str, Decimal | None] = {}
        self._bar_seen: set[str] = set()
        self._instruments: dict[str, tuple[MarketRules, LadderInstrument]] = {}
        self._clocks: dict[str, SymbolClock] = {}
        self._halt_books: dict[str, Rulebook | None] = {}  # rulebooks with a suspended version
        self._seq = itertools.count(1)
        self._linked = False
        self._last_close: dict[str, Decimal] = {}
        self._venue_ids = itertools.count(1)
        self._trade_ids = itertools.count(1)
        self.fills = 0
        self._resp_ids = itertools.count(1)

    # -- Venue interface --------------------------------------------------------------

    def connect(self, sink: Callable[[Event], None], clock: Clock, accounting: Accounting) -> None:
        self._sink, self._clock, self._accounting = sink, clock, accounting

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    @property
    def open_order_count(self) -> int:
        return sum(1 for o in self._orders.values() if o.state != "done")

    def _set_latency(self, spec: object | dict) -> None:
        """Install the entry / response latency model (constants avoid the hft import)."""
        from vietquant.hft import latency as hl

        if isinstance(spec, dict):
            cfg = dict(spec)
            kind = str(cfg.pop("model", "constant"))
            if kind == "constant":
                spec = hl.ConstantLatency(
                    int(cfg.get("entry_ns", 0)), int(cfg.get("response_ns", 0))
                )
            elif kind == "intp":
                spec = hl.IntpOrderLatency.from_csv(
                    cfg["table"], latency_offset_ns=int(cfg.get("offset_ns", 0))
                )
            elif kind == "cubic":
                spec = hl.CubicLatency(
                    int(cfg["min_entry_ns"]),
                    min_response_ns=cfg.get("min_response_ns"),
                    jitter=float(cfg.get("jitter", 0.5)),
                    jitter_clip=float(cfg.get("jitter_clip", 0.1)),
                    jitter_unit=float(cfg.get("jitter_unit", 10.0)),
                    seed=int(cfg.get("seed", 0)),
                )
            else:
                raise ValueError(f"unknown latency model {kind!r}; use constant, intp or cubic")
        if not (hasattr(spec, "entry") and hasattr(spec, "response")):
            raise ValueError("latency needs entry(ts, order) and response(ts, order)")
        if isinstance(spec, hl.ConstantLatency):
            self._entry_const, self._resp_const = spec.entry_ns, spec.response_ns
            self._latency = None
        else:
            self._entry_const = self._resp_const = None
            self._latency = spec

    def _standin(self, o: _Order) -> object:
        """The hft ``Order`` a latency model is asked about."""
        from vietquant.hft.orders import Order as HftOrder

        return HftOrder(
            o.seq, o.request.side.sign, 0, max(1, int(o.remaining)), local_ts=self._now()
        )

    def _entry(self, o: _Order | None) -> int:
        if self._entry_const is not None:
            return self._entry_const
        assert self._latency is not None
        if o is None:
            return 0
        return int(self._latency.entry(self._now(), self._standin(o)))  # type: ignore[attr-defined]

    def _response(self, o: _Order) -> int:
        if o.skip_resp:
            return 0
        if self._resp_const is not None:
            return self._resp_const
        assert self._latency is not None
        delay = int(self._latency.response(self._now(), self._standin(o)))  # type: ignore[attr-defined]
        if delay < 0:
            raise ValueError("a latency model returned a negative response latency")
        return delay

    def submit(self, request: OrderRequest) -> None:
        if request.client_order_id in self._orders:
            raise ValueError(f"duplicate client order id {request.client_order_id!r}")
        now = self._now()
        order = _Order(request, next(self._seq), now, request.quantity)
        self._orders[request.client_order_id] = order
        self._by_instrument.setdefault(order.instrument, []).append(order)
        if order.spec is not None and order.spec.basket is not None:
            self._join_basket(order)
        link = None if order.spec is None else order.spec.contingency
        if link is not None:
            self._linked = True
            self._contingency.register(request.client_order_id, link)
            parent = None if link.parent_id is None else self._orders.get(str(link.parent_id))
            if parent is not None and parent.state == "done":
                filled = parent.total - parent.remaining
                self._apply(
                    self._contingency.on_terminal(parent.request.client_order_id, "ended", filled)
                )
        delay = self._entry(order)
        order.entry_ns = max(delay, 0)
        if delay >= 0 and self._exchange:
            order.x_arrive = now + delay + self.clock_offset_ns
            self._at_exchange(
                order.instrument,
                order.x_arrive,
                delay,
                lambda o=order: self._activate(o),
                f"{self.name}/arrive/{request.client_order_id}",
            )
            return
        if delay == 0:
            self._activate(order)
            return
        assert self._clock is not None
        if delay < 0:
            self._clock.set_alarm(
                f"{self.name}/arrive/{request.client_order_id}",
                now - delay,
                lambda _ev, o=order: self._reject_entry(o),
            )
            return
        self._clock.set_alarm(
            f"{self.name}/arrive/{request.client_order_id}",
            now + delay,
            lambda _ev, o=order: self._activate(o),
        )

    def _reject_entry(self, o: _Order) -> None:
        """The latency model rejects the request: the runtime hears of it ``-entry`` ns later."""
        if o.state != "inflight":
            return
        o.skip_resp = True
        o.state = "working"
        self._finish(o, OrderState.REJECTED, "rejected on entry")

    def _request(self, kind: str, client_order_id: str, action: Callable[[], None]) -> None:
        """Run a cancel / modify after its entry latency (a negative latency refuses it)."""
        o = self._orders.get(client_order_id)
        delay = self._entry(o)
        name = f"{self.name}/{kind}/{client_order_id}/{next(self._seq)}"
        if o is not None and delay >= 0 and self._exchange:
            self._at_exchange(
                o.instrument, self._now() + delay + self.clock_offset_ns, delay, action, name
            )
            return
        if delay == 0:
            action()
            return
        assert self._clock is not None
        now = self._now()
        if delay < 0:
            self._clock.set_alarm(
                name,
                now - delay,
                lambda _ev: self._emit(
                    LogEvent(
                        ts_event=self._now(),
                        ts_init=self._now(),
                        level="warning",
                        message=f"{kind} rejected on entry",
                        source=self.name,
                        data={"client_order_id": client_order_id},
                    )
                ),
            )
            return
        self._clock.set_alarm(name, now + delay, lambda _ev: action())

    def cancel(self, client_order_id: str) -> None:
        self._request("cancel", client_order_id, lambda: self._cancel_now(client_order_id))

    def modify(
        self,
        client_order_id: str,
        *,
        price: Decimal | None = None,
        quantity: Decimal | None = None,
        trigger_price: Decimal | None = None,
    ) -> None:
        """Amend an open order: new limit price, total quantity and/or trigger.  The order loses
        its queue priority and, on bars, next acts at the next bar; the entry latency applies."""
        self._request(
            "modify",
            client_order_id,
            lambda: self._modify_now(client_order_id, price, quantity, trigger_price),
        )

    def link(self, kind: ContingencyKind, client_order_ids: Sequence[str], group_id: str) -> None:
        """Make open orders an OCO / OUO group (a later fill of one acts on the others)."""
        for cid in client_order_ids:
            o = self._orders.get(cid)
            if o is None or o.state == "done":
                raise ValueError(f"order {cid!r} is not open at the venue")
        self._contingency.link(kind, list(client_order_ids), group_id)
        self._linked = True
        for cid in client_order_ids:
            o = self._orders[cid]
            parent = (
                None
                if o.spec is None or o.spec.contingency is None
                else o.spec.contingency.parent_id
            )
            link = Contingency(kind, group_id, parent)
            o.spec = replace(o.spec or OrderSpec(), contingency=link)
            if o.bo is None:
                o.bo = BarOrder(self._domain_order(o))
                o.bo.cond = o.cond
            else:
                o.bo.order = self._domain_order(o)

    def feed_lag(self) -> dict[str, dict[str, object]]:
        """Receive-delay statistics per instrument: ``count``, ``min_ns``, ``median_ns``,
        ``p99_ns`` (median and p99 estimated from up to 4,096 sampled events) and ``negative``
        (events whose lag was below zero: the local clock is behind the exchange's).  The lag is
        ``ts_init - ts_event + clock_offset_ns``; bar events are not counted."""
        return {name: lag.summary() for name, lag in sorted(self._lag.items())}

    def _unit_of(self, instrument: str) -> Decimal:
        """Queue size unit: ``queue_unit`` if configured, else ``min(1, lot_size)``."""
        if self._unit is not None:
            return self._unit
        unit = self._units.get(instrument)
        if unit is None:
            unit = self._units[instrument] = min(Decimal(1), self._resolve(instrument).lot_size)
        return unit

    def _bound(self, instrument: str) -> int:
        lag = self._lag.get(instrument)
        return 0 if lag is None else lag.bound

    def _at_exchange(
        self, instrument: str, x: int, entry: int, fn: Callable[[], None], alarm: str
    ) -> None:
        """Run ``fn`` (an arrival, cancel or modify) when the exchange clock reaches ``x``: before
        the first market event of ``instrument`` stamped at or after ``x``, or at the fallback
        ``now + entry + feed lag`` of a quiet feed."""
        now = self._now()
        fallback = now + entry + self._bound(instrument)
        if fallback <= now:
            self._run_at(instrument, x, fn)
            return
        assert self._clock is not None
        self._pending.setdefault(instrument, []).append(_Pending(x, next(self._seq), fn, alarm))
        self._clock.set_alarm(
            alarm, fallback, lambda _ev, i=instrument, at=x: self._drain(i, upto=at)
        )

    def _run_at(self, instrument: str, x: int, fn: Callable[[], None]) -> None:
        """Run a request at exchange time ``x``, after the book changes already held back."""
        if self._blocks:
            self._flush(instrument)
        previous, self._xs = self._xs, x
        try:
            fn()
        finally:
            self._xs = previous

    def _drain(self, instrument: str, upto: int) -> None:
        """Run the pending requests of ``instrument`` due at exchange time ``upto``, in order."""
        items = self._pending.get(instrument)
        if not items:
            return
        due = [i for i in items if i.x <= upto]
        if not due:
            return
        if len(due) == len(items):
            del self._pending[instrument]
        else:
            self._pending[instrument] = [i for i in items if i.x > upto]
        due.sort(key=lambda i: (i.x, i.seq))
        assert self._clock is not None
        for item in due:
            self._clock.cancel_timer(item.alarm)
        for item in due:
            self._run_at(instrument, item.x, item.fn)

    def _apply_at(self, event: Event, handler: Callable[[Any], None]) -> None:
        """Apply a market event at its exchange time (reports it causes carry that time)."""
        previous, self._xs = self._xs, event.ts_event
        try:
            handler(event)
        finally:
            self._xs = previous

    def _flush(self, instrument: str) -> None:
        """Apply the book changes of ``instrument`` held back for the prints of their block, in
        arrival order."""
        block = self._blocks.get(instrument)
        if block is None or not block.items:
            return
        items, block.items = block.items, []
        for handler, event in items:
            self._apply_at(event, handler)

    def _arm_block(self, instrument: str, block: _Block) -> None:
        if instrument in self._block_alarms:
            return
        assert self._clock is not None
        self._block_alarms.add(instrument)
        self._clock.set_alarm(
            f"{self.name}/block/{instrument}",
            block.due,
            lambda _ev, i=instrument: self._block_over(i),
        )

    def _block_over(self, instrument: str) -> None:
        """The grace period of a held book change ended: no print came, apply it."""
        self._block_alarms.discard(instrument)
        block = self._blocks.get(instrument)
        if block is None or not block.items:
            return
        if block.due > self._now():
            self._arm_block(instrument, block)  # the held change is a newer one
        else:
            self._flush(instrument)

    def _moves_queue(self, event: Event, instrument: str) -> bool:
        """Whether ``event`` changes the displayed size at a price where one of the venue's
        resting limit orders queues."""
        orders = self._by_instrument.get(instrument)
        if not orders:
            return False
        kind = type(event)
        market = self._markets.get(instrument)
        # with depth, a quote drops the levels its best price has moved past
        drops = kind is QuoteTick and market is not None and market.depth is not None
        for o in orders:
            if o.state != "working" or o.q is None or o.eff_kind != "limit" or o.held:
                continue
            price = o.eff_price
            buy = o.request.side is Side.BUY
            if kind is BookDelta:
                if (event.side is Side.BUY) is not buy or event.price != price:  # type: ignore[attr-defined]
                    continue
                size = event.size  # type: ignore[attr-defined]
            elif kind is QuoteTick:
                touch = event.bid if buy else event.ask  # type: ignore[attr-defined]
                if touch == price:
                    size = event.bid_size if buy else event.ask_size  # type: ignore[attr-defined]
                elif drops and touch is not None and (touch < price if buy else touch > price):
                    size = _ZERO
                else:
                    continue
            else:  # BookSnapshot
                size = _ZERO
                for level in event.bids if buy else event.asks:  # type: ignore[attr-defined]
                    if level.price == price:
                        size = level.size
                        break
            if size != o.level_seen:
                return True
        return False

    def _in_block(
        self, instrument: str, event: Event, handler: Callable[[Any], None], ts: int
    ) -> bool:
        """Block bookkeeping of a tick event on the exchange clock; ``True`` when the event is
        held back, ``False`` for the caller to apply it as usual.

        A print is applied as it arrives.  A book change that moves a queue is held until the
        block ends (an event with another stamp, a request reaching the exchange, the end of the
        data, or ``_BLOCK_GRACE_NS`` of local time), and so is every change after it, which keeps
        their order: the change already contains every print of its block, and a print arriving
        after it would otherwise be counted twice, once by the clamp and once as a trade."""
        blocks = self._blocks
        block = blocks.get(instrument)
        if block is not None and block.ts != ts:
            self._flush(instrument)
            del blocks[instrument]
            block = None
        if type(event) is TradeTick:
            return False
        if block is None or not block.items:
            if not self._moves_queue(event, instrument):
                return False
            if block is None:
                block = blocks[instrument] = _Block(ts)
            block.due = self._now() + _BLOCK_GRACE_NS
            self._arm_block(instrument, block)
        block.items.append((handler, event))
        return True

    def _tick(self, event: Event, handler: Callable[[Any], None]) -> None:
        """One tick-path market event: record its feed lag, run the requests that reached the
        exchange before it, then apply it (reports it causes carry its exchange time)."""
        instrument = event.instrument  # type: ignore[attr-defined]
        lag = self._lag.get(instrument)
        if lag is None:
            lag = self._lag[instrument] = FeedLag()
        delay = event.ts_init - event.ts_event + self.clock_offset_ns
        lag.add(delay)
        if self._by_instrument.get(instrument):
            self._halt_sweep(instrument, event.ts_event)
        if delay > _LAG_WARN_NS and instrument not in self._lag_warned:
            self._lag_warned.add(instrument)
            now = self._now()
            self._emit(
                LogEvent(
                    ts_event=now,
                    ts_init=now,
                    level="warning",
                    message=(
                        f"{instrument}: market data arrives {delay / NS_PER_SECOND:.1f} s after "
                        "its exchange time; check the host clock (venue.clock_offset_ns)"
                    ),
                    source=self.name,
                    data={"instrument": instrument},
                )
            )
        if not self._exchange:
            handler(event)
            return
        ts = event.ts_event
        if instrument in self._pending:
            self._drain(instrument, upto=ts)
        if (instrument in self._blocks or self._by_instrument.get(instrument)) and self._in_block(
            instrument, event, handler, ts
        ):
            return
        self._xs = ts
        try:
            handler(event)
        finally:
            self._xs = None

    def on_market_events(self, events: Sequence[Event]) -> None:
        bars: list[BarEvent] = []
        for event in events:
            kind = type(event)
            if kind is TradeTick:
                self._tick(event, self._on_trade)
            elif kind is QuoteTick:
                self._tick(event, self._on_quote)
            elif kind is BookSnapshot or kind is BookDelta:
                self._tick(event, self._on_book)
            elif kind is StatusEvent:
                if self._blocks:
                    self._flush(event.instrument)  # type: ignore[attr-defined]
                self._on_status(event)  # type: ignore[arg-type]
            elif kind is BarEvent:
                bars.append(event)  # type: ignore[arg-type]
        if bars:
            self._on_bars(bars)

    # -- helpers ----------------------------------------------------------------------

    def _now(self) -> int:
        assert self._clock is not None
        return self._clock.now_ns

    def _resolve(self, instrument: str) -> MarketRules:
        """The rules of ``instrument`` in force now (a rulebook is resolved by the venue date)."""
        source = self._rules_of(instrument)
        if not isinstance(source, Rulebook):
            return source
        clock = self._clocks.get(instrument)
        if clock is not None and clock.rules is not None:
            return clock.rules  # the bar path's date-rolled rules (bar date, not wall time)
        tz = source.latest.rules.calendar.tz
        return rules_on(source, from_ns(self._now()).astimezone(tz).date())

    def _halt_book(self, instrument: str) -> Rulebook | None:
        """The rulebook of ``instrument`` if one of its versions is suspended (looked up once)."""
        if instrument not in self._halt_books:
            source = self._rules_of(instrument)
            self._halt_books[instrument] = (
                source
                if isinstance(source, Rulebook) and any(v.suspended for v in source.versions)
                else None
            )
        return self._halt_books[instrument]

    def _halted(self, instrument: str, market: _Market, ts: int) -> bool:
        """No matching at ``ts``: a status halt, or a venue date the rulebook suspends."""
        if market.status is InstrumentStatus.HALTED:
            return True
        book = self._halt_book(instrument)
        return book is not None and book.at(_venue_date(book, ts)).suspended

    def _halt_at(self, instrument: str, ts: int) -> str | None:
        """The rulebook's refusal (:func:`~vietquant.markets.rulebook.halt_on`) for
        ``instrument`` on the venue date of ``ts`` once it never trades again
        (:func:`~vietquant.markets.rulebook.resumes_on`); an order waits through a suspension
        that ends."""
        book = self._halt_book(instrument)
        if book is None:
            return None
        day = _venue_date(book, ts)
        return None if resumes_on(book, day) is not None else halt_on(book, day)

    def _halt(self, instrument: str) -> str | None:
        """The refusal for a new or released order on ``instrument`` now: the bar clock's (bar
        date), else by the venue date of the clock (a quote can be a day ahead of the last bar)."""
        clock = self._clocks.get(instrument)
        return (None if clock is None else clock.halt) or self._halt_at(instrument, self._now())

    def _halt_sweep(self, instrument: str, ts: int) -> None:
        """Tick path: once the rulebook ends trading on the venue date of ``ts``, reject the working
        orders of ``instrument`` (once each: a rejected order is gone) with the refusal."""
        reason = self._halt_at(instrument, ts)
        if reason is not None:
            for o in list(self._by_instrument[instrument]):
                if o.state == "working" and not o.held:
                    self._finish(o, OrderState.REJECTED, reason)

    def _emit(self, event: Event) -> None:
        assert self._sink is not None
        self._sink(event)

    def _send(self, o: _Order, event: Event) -> None:
        """Deliver an order / fill report to the runtime after the response latency, keeping one
        order's reports in order."""
        now = self._now()
        xs = self._xs  # the change happened at exchange time xs: nobody hears of it sooner
        base = now if xs is None else xs - self.clock_offset_ns
        at = max(base + self._response(o), now, o.last_delivery)
        if at <= now and not o.in_flight:
            self._emit(event)
            return
        assert self._clock is not None
        o.last_delivery = at
        self._reports_out += 1
        self._reports_last = max(self._reports_last, at)
        if o.in_flight is None:
            o.in_flight = deque()
        o.in_flight.append(replace(event, ts_init=at) if at > now else event)
        self._clock.set_alarm(
            f"{self.name}/resp/{next(self._resp_ids)}", at, lambda _ev, x=o: self._deliver(x)
        )

    def reports_due(self) -> int | None:
        """When the last order or fill report now on its way to the runtime is due (``None``
        when none is): a backtest that runs out of data runs on to it, so the changes the
        exchange already made reach the strategies and the account.  It is called when the data
        is over, which ends every exchange block: the book changes still held back for a print
        are applied first."""
        for instrument in list(self._blocks):
            self._flush(instrument)
        return self._reports_last if self._reports_out else None

    def _deliver(self, o: _Order) -> None:
        # One alarm per report, but each alarm sends the order's oldest report: a wall clock can
        # fire two alarms set for one instant in either order (asyncio does not keep ties in
        # order), and an ACCEPTED must not reach the runtime after the REJECTED that followed it.
        assert o.in_flight
        event = o.in_flight.popleft()
        if not o.in_flight:  # the venue keeps thousands of finished orders, and an empty deque
            o.in_flight = None  # holds a block of 528 bytes
        self._reports_out -= 1
        now = self._now()
        if now > event.ts_init:
            # A wall clock (paper) fires the alarm after its time; the runtime hears the report
            # now, and a stamp in the past would put it behind events already published.
            event = replace(event, ts_init=now)
        self._emit(event)

    def _stamp(self, now: int) -> int:
        """``ts_event`` of a report: the exchange time of the change it describes (the local
        time in ``match_clock="arrival"`` mode)."""
        if not self._exchange:
            return now
        xs = self._xs
        return now + self.clock_offset_ns if xs is None else xs

    def _order_event(
        self, o: _Order, state: OrderState, reason: str = "", code: str = ""
    ) -> OrderEvent:
        now = self._now()
        req = o.request
        # One order's reports never step back in exchange time: a request run after a fill the
        # exchange had already made (a local clock behind the exchange's) would be dated before
        # it, and the OMS drops the quantity of a report older than one it has applied.
        o.stamped = stamp = max(self._stamp(now), o.stamped)
        return OrderEvent(
            ts_event=stamp,
            ts_init=now,
            client_order_id=req.client_order_id,
            instrument=req.instrument,
            state=state,
            side=req.side,
            quantity=o.total,
            order_type=req.order_type,
            price=o.shown_price,
            filled=o.total - o.remaining,
            venue_order_id=o.venue_id,
            reason=reason,
            trigger_price=None if o.spec is None else o.spec.trigger_price,
            reason_code=code,
        )

    def _finish(self, o: _Order, state: OrderState, reason: str, code: str = "") -> None:
        o.state = "done"
        o.label = state
        self._by_instrument[o.instrument].remove(o)
        if self._retain is not None:  # forget the oldest finished orders past retain_orders
            done = self._done
            done.append(o.request.client_order_id)
            while len(done) > self._retain:
                old = done.popleft()
                self._orders.pop(old, None)
                self._contingency.forget(old)
        self._send(o, self._order_event(o, state, reason, code))
        actions = self._contingency.on_terminal(
            o.request.client_order_id, state.value, o.total - o.remaining
        )
        if actions:
            self._apply(actions)

    def _working(self, instrument: str) -> list[_Order]:
        return [
            o
            for o in self._by_instrument.get(instrument, ())
            if o.state == "working" and not o.held and not o.releasing
        ]

    def _report(self, o: _Order, state: OrderState, reason: str) -> None:
        """Tell the runtime about a non-terminal state change and remember it."""
        o.label = state
        self._send(o, self._order_event(o, state, reason))

    def _notes(self, o: _Order, notes: Sequence[ord_.Note]) -> None:
        for status, reason in notes:
            state = _STATE_OF.get(status)
            if state is not None:
                self._report(o, state, reason)

    # -- contingency ------------------------------------------------------------------

    def _apply(self, actions: list, reference: Decimal | None = None) -> None:
        for action in actions:
            o = self._orders.get(action.id)
            if o is None or o.state == "done":
                continue
            if isinstance(action, Cancel):
                self._finish(o, OrderState.CANCELED, action.reason)
            elif isinstance(action, Reduce):
                self._reduce(o, action)
            elif isinstance(action, Release):
                self._release(o, action, reference)

    def _resize(self, o: _Order, total: Decimal) -> None:
        filled = o.total - o.remaining
        o.total = total
        o.remaining = total - filled
        if o.bo is not None:
            o.bo.order = replace(o.bo.order, quantity=total)
            if o.bo.work is not None:
                o.bo.work = replace(o.bo.work, quantity=total)

    def _reduce(self, o: _Order, action: Reduce) -> None:
        if action.by >= o.remaining:
            self._finish(o, OrderState.CANCELED, f"{action.reason}: reduced to zero")
            return
        self._resize(o, o.total - action.by)
        o.nominal -= action.by
        self._report(o, o.label, f"{action.reason}: reduced by {action.by}")

    def _release(self, o: _Order, action: Release, reference: Decimal | None) -> None:
        if o.state == "inflight":  # released before it reached the venue
            o.held, o.cap = False, action.cap
            return
        target = min(o.nominal, action.cap)
        filled = o.total - o.remaining
        if not o.held:  # an already released child follows its parent's partial fills
            total = max(target, filled)
            if total > filled and total != o.total:
                self._resize(o, total)
                self._report(o, o.label, f"{action.reason}: sized to {total}")
            return
        o.held = False
        if target <= 0:
            self._finish(o, OrderState.CANCELED, f"{action.reason}: nothing to protect")
            return
        if target != o.total:
            self._resize(o, target)
        reason = self._halt(o.instrument)
        if reason is not None:  # a held order outlives the sweep that rejects working ones
            self._finish(o, OrderState.REJECTED, reason)
            return
        now = self._now()
        o.ready = now
        o.trail_since = now
        self._report(o, OrderState.RELEASED, f"{action.reason}: sized to {target}")
        if o.kind in _TRAIL_KINDS and o.bo is not None:
            self._start_trail(o, reference)
        market = self._markets.get(o.instrument)
        if market is not None and market.has_price and not self._halted(o.instrument, market, now):
            self._arrive(o, market)

    def _start_trail(self, o: _Order, reference: Decimal | None) -> None:
        assert o.bo is not None
        market = self._markets.get(o.instrument)
        if reference is None and market is not None:
            reference = market.last
        if reference is None:
            reference = self._cache_close(o.instrument)
        instrument = self._instrument(o.instrument, self._resolve(o.instrument))
        ord_.init_trail(o.bo.order, o.cond, instrument, reference)
        o.bo.cond = o.cond

    def _cancel_now(self, client_order_id: str) -> None:
        o = self._orders.get(client_order_id)
        if o is None or o.state == "done":
            now = self._now()
            notice = LogEvent(
                ts_event=self._stamp(now),
                ts_init=now,
                level="warning",
                message="cancel ignored: order is not open at the venue",
                source=self.name,
                data={"client_order_id": client_order_id},
            )
            if o is None:
                self._emit(notice)
            else:
                # a request reject reaches the runtime after the order's own reports, one response
                # latency after the exchange saw the request (as in the tick simulator)
                self._send(o, notice)
            return
        self._finish(o, OrderState.CANCELED, "canceled by request")

    def _modify_now(
        self,
        client_order_id: str,
        price: Decimal | None,
        quantity: Decimal | None,
        trigger_price: Decimal | None,
    ) -> None:
        o = self._orders.get(client_order_id)

        def refuse(why: str) -> None:
            now = self._now()
            self._emit(
                LogEvent(
                    ts_event=now,
                    ts_init=now,
                    level="warning",
                    message=f"modify rejected: {why}",
                    source=self.name,
                    data={"client_order_id": client_order_id},
                )
            )

        if o is None or o.state == "done":
            return refuse("order is not open at the venue")
        req = o.request
        filled = o.total - o.remaining
        new_total = o.total if quantity is None else quantity
        if new_total <= filled:
            return refuse(f"quantity {new_total} does not exceed the filled quantity {filled}")
        if price is not None and req.order_type not in _LIMIT_KINDS:
            return refuse(f"a {req.order_type} order has no price")
        if trigger_price is not None:
            if req.order_type not in _TRIGGER_KINDS or o.triggered:
                return refuse("the order has no pending trigger price")
        new_price = o.shown_price if price is None else price
        spec = o.spec
        if trigger_price is not None:
            assert spec is not None
            spec = replace(spec, trigger_price=trigger_price)
        rules = self._resolve(req.instrument)
        why = rules.check_order(req.side, new_total, new_price, self._reference.get(req.instrument))
        if why:
            return refuse(why)
        market = self._markets.get(o.instrument)
        live = (
            o.kind == "limit"
            and o.state == "working"
            and not o.held
            and market is not None
            and market.has_price
            and not self._halted(o.instrument, market, self._now())
        )
        if live and price is not None and o.spec is not None and o.spec.post_only:
            assert market is not None
            if self._would_cross(o, market, price):
                return refuse("post-only order would take liquidity")
        old = (o.total, o.shown_price, None if o.spec is None else o.spec.trigger_price)
        self._report(o, OrderState.PENDING_UPDATE, "amendment pending")
        o.total, o.remaining, o.nominal = new_total, new_total - filled, new_total
        o.shown_price = new_price
        if price is not None and o.eff_kind in _LIMIT_KINDS:
            o.eff_price = price
        o.spec = spec
        if o.bo is not None:
            o.bo.order = self._domain_order(o)
            work = o.bo.work
            if work is not None:
                limit = (
                    price
                    if price is not None and work.limit_price is not None
                    else work.limit_price
                )
                o.bo.work = replace(work, quantity=new_total, limit_price=limit)
        o.seq = next(self._seq)  # back of the queue
        o.ready = self._now()
        if self._exchange:
            o.x_arrive = self._xs if self._xs is not None else o.ready + self.clock_offset_ns
        o.checked = False
        if o.kind == "limit" and o.state == "working" and market is not None and market.has_price:
            self._rest(o, market)
        parts = [f"quantity {old[0]} -> {new_total}"] if new_total != old[0] else []
        if new_price != old[1]:
            parts.append(f"price {old[1]} -> {new_price}")
        if trigger_price is not None and trigger_price != old[2]:
            parts.append(f"trigger {old[2]} -> {trigger_price}")
        self._report(
            o,
            OrderState.ACCEPTED,
            "modified: " + (", ".join(parts) or "no change") + "; queue priority lost",
        )
        if live and o.state == "working":
            assert market is not None
            self._take(
                o, market
            )  # an amendment to a marketable price takes liquidity like a new order
            if o.state == "working":
                self._rest(o, market)

    # -- arrival ----------------------------------------------------------------------

    def _activate(self, o: _Order) -> None:
        if o.state != "inflight":
            return
        req = o.request
        rules = self._resolve(req.instrument)
        reason = self._halt(req.instrument) or self._validate(o, rules)
        if not reason and rejected(self._reject_prob, self._reject_seed, o.seq, o.ts_submit):
            reason = "rejected by the venue (reject_prob)"
        if reason:
            o.state = "working"  # so _finish can remove it
            self._finish(o, OrderState.REJECTED, reason)
            return
        o.state = "working"
        o.venue_id = f"{self._prefix}-{next(self._venue_ids)}"
        link = None if o.spec is None else o.spec.contingency
        if (
            link is not None
            and link.parent_id is not None
            and self._contingency.is_held(req.client_order_id)
        ):
            o.held = True
        elif o.cap is not None and o.cap < o.total:
            self._resize(o, o.cap)
            o.nominal = o.cap
        why = "held until the parent order fills" if o.held else ""
        self._report(o, OrderState.ACCEPTED, why)
        if req.order_type in CONDITIONAL_ORDER_TYPES and not rules.supports_order_type(
            req.order_type
        ):
            o.emulated = True
            if o.bo is not None:
                o.bo.emulated = True
            self._report(
                o,
                OrderState.EMULATED,
                f"held client-side: {rules.id} has no native {req.order_type}",
            )
        if o.spec is not None and o.spec.expire_ts_ns is not None:
            self._arm_expiry(o, o.spec.expire_ts_ns)
        market = self._markets.get(o.instrument)
        if o.held or o.kind in _AUCTION_TYPES or market is None or not market.has_price:
            if not o.held and o.kind in _TRAIL_KINDS:
                self._start_trail(o, None)
            return  # waits for an auction print, the parent, or for bars / the first price
        if self._halted(o.instrument, market, self._now()):
            return
        if o.kind in _TRAIL_KINDS:
            self._start_trail(o, None)
        self._arrive(o, market)

    def _arrive(self, o: _Order, market: _Market) -> None:
        """An order that is live and has a price to meet: trigger it, post-only check, or match."""
        if o.request.order_type in _BOARD_KINDS:
            self._finish(
                o,
                OrderState.REJECTED,
                f"{o.request.order_type} orders are modelled on bar-fed instruments only",
            )
            return
        if o.spec is not None and o.spec.post_only and not o.triggered:
            if self._would_cross(o, market):
                self._finish(
                    o, OrderState.REJECTED, "post-only order would take liquidity", WOULD_TAKE
                )
                return
        if o.kind in _TRIGGER_KINDS or o.kind in _TRAIL_KINDS:
            self._check_trigger(o, market)
            return
        self._match_arrival(o, market)

    def _would_cross(self, o: _Order, market: _Market, limit: Decimal | None = None) -> bool:
        limit = o.price if limit is None else limit
        assert limit is not None
        opposite = market.ask if o.request.side is Side.BUY else market.bid
        if opposite is None:
            opposite = market.last
        if opposite is None:
            return False
        return opposite <= limit if o.request.side is Side.BUY else opposite >= limit

    def _arm_expiry(self, o: _Order, expiry: int) -> None:
        assert self._clock is not None
        if expiry > self._now():
            self._clock.set_alarm(
                f"{self.name}/gtd/{o.request.client_order_id}",
                expiry,
                lambda _ev, x=o, e=expiry: self._expire_now(x, e),
            )
        else:
            self._expire_now(o, expiry)

    def _bar_fed(self, instrument: str) -> bool:
        market = self._markets.get(instrument)
        return instrument in self._bar_seen and not (market is not None and market.has_price)

    def _expire_now(self, o: _Order, expiry: int) -> None:
        if o.state == "done" or self._bar_fed(o.instrument):
            return  # bar-fed orders expire with the first bar after the expiry (see _on_bars)
        self._finish(o, OrderState.EXPIRED, f"gtd order expired at {expiry}")

    def _domain_order(self, o: _Order) -> Order:
        """The bar engine's :class:`Order` for ``o`` (the shared conditional logic works on it)."""
        req = o.request
        kind = _BAR_TYPES.get(req.order_type)
        if kind is None:
            raise ValueError(f"order type {req.order_type!r} has no simulated equivalent")
        spec = o.spec or OrderSpec()
        limit = o.shown_price if req.order_type in _LIMIT_KINDS else None
        symbol = split_instrument(req.instrument)[1]
        return Order(
            o.seq,
            symbol,
            req.side,
            o.total,
            kind,
            limit,
            TimeInForce(req.time_in_force),
            o.ts_submit,
            "",
            spec.trigger_price,
            spec.trail,
            spec.post_only,
            spec.reduce_only,
            spec.expire_ts_ns,
            spec.contingency,
        )

    def _validate(self, o: _Order, rules: MarketRules) -> str | None:
        req = o.request
        kind = req.order_type
        if kind not in ("market", "limit", "NEGOTIATED") and kind not in rules.order_types:
            if not (kind in CONDITIONAL_ORDER_TYPES and self.emulate_conditional):
                return f"order type {kind!r} is not supported by {rules.id}"
        if kind == "limit" and req.price is None:
            return "limit order needs a price"
        if kind in _LIMIT_KINDS and req.price is None:
            return f"{kind} order needs a price"
        if kind not in _LIMIT_KINDS and req.price is not None:
            return f"{kind} order must not carry a price"
        spec = o.spec
        trigger = None if spec is None else spec.trigger_price
        if kind in _TRIGGER_KINDS and trigger is None:
            return f"{kind} order needs a trigger price"
        if kind in _TRAIL_KINDS and (spec is None or spec.trail is None):
            return f"{kind} order needs a trail"
        if req.time_in_force == "gtd" and (spec is None or spec.expire_ts_ns is None):
            return "gtd orders need an expiry"
        if spec is not None and spec.basket is not None:
            if kind not in ("market", "limit", "ATO", "ATC") or not spec.is_plain_leg:
                return "basket legs must be plain market, limit, at_open or at_close orders"
        if kind in _BOARD_KINDS or self._boards.active:
            why = self._boards.entry_issue(
                _BAR_TYPES.get(kind, OrderType.MARKET), req.quantity, rules
            )
            if why:
                return why
        plain_leg = spec is not None and spec.basket is not None and spec.is_plain_leg
        if (spec is not None and not plain_leg) or kind in ("MTL", *CONDITIONAL_ORDER_TYPES):
            try:
                domain = self._domain_order(o)
            except ValueError as exc:
                return str(exc)
            o.bo = BarOrder(domain, wait_bars=0 if spec is None else spec.wait_bars)
            o.bo.cond = o.cond
        if kind == "NEGOTIATED":
            return None  # size, step and band are checked when the order first meets a bar
        reference = self._reference.get(req.instrument)
        reason = rules.check_order(req.side, req.quantity, req.price, reference)
        if reason is None and trigger is not None:
            why = rules.check_order(req.side, req.quantity, trigger, reference)
            if why:
                return f"trigger {why}"
        return reason

    def _ref_price(self, o: _Order, market: _Market) -> Decimal | None:
        """The price a trigger is judged against (``trigger_source``)."""
        sell = o.request.side is Side.SELL
        mid = (
            (market.bid + market.ask) / 2
            if market.bid is not None and market.ask is not None
            else None
        )
        if self.trigger_source == "bid_ask":
            side_price = market.bid if sell else market.ask
            return side_price if side_price is not None else market.last
        if self.trigger_source == "mid":
            return mid if mid is not None else market.last
        return market.last if market.last is not None else mid

    def _check_trigger(self, o: _Order, market: _Market) -> None:
        """Tick path: fire a stop / touch / trailing order when the reference price crosses."""
        if o.state != "working" or o.held or o.triggered or o.bo is None:
            return
        ref = self._ref_price(o, market)
        if ref is None:
            return
        side = o.request.side
        kind = o.kind
        instrument = self._instrument(o.instrument, self._resolve(o.instrument))
        if kind in _TRAIL_KINDS:
            trail = o.bo.order.trail
            assert trail is not None
            if ord_.trail_tick(side, trail, o.cond, ref, instrument):
                assert o.cond.level is not None
                self._fire(o, market, o.cond.level, ref, instrument)
            return
        spec = o.spec
        assert spec is not None and spec.trigger_price is not None
        level = spec.trigger_price
        if ord_.price_hit(side, level, ref, stop=kind in ("STOP", "STOP_LIMIT")):
            self._fire(o, market, level, ref, instrument)

    def _fire(
        self, o: _Order, market: _Market, level: Decimal, ref: Decimal, instrument: Instrument
    ) -> None:
        assert o.bo is not None
        o.triggered = o.bo.triggered = True
        rules = self._resolve(o.instrument)
        kind, side = o.kind, o.request.side
        self._report(o, OrderState.TRIGGERED, f"trigger {level} reached at {ref}")
        if kind in ("STOP_LIMIT", "LIT"):
            o.eff_kind, o.eff_price = "limit", o.request.price
        elif kind == "TRAILING_STOP_LIMIT":
            trail = o.bo.order.trail
            assert trail is not None
            raw = level - trail.limit_offset if side is Side.SELL else level + trail.limit_offset
            o.eff_kind, o.eff_price = "limit", instrument.round_price(raw, side)
        else:
            use_mtl = o.emulated and rules.supports_order_type("MTL")
            o.eff_kind, o.eff_price = ("MTL" if use_mtl else "market"), None
        if o.emulated and self.stop_latency_ns > 0:
            assert self._clock is not None
            o.releasing = True
            self._clock.set_alarm(
                f"{self.name}/release/{o.request.client_order_id}",
                self._now() + self.stop_latency_ns,
                lambda _ev, x=o: self._release_stop(x),
            )
            return
        self._release_report(o)
        self._match_arrival(o, market)

    def _release_report(self, o: _Order) -> None:
        if not o.emulated:
            return
        native = (
            "MTL"
            if o.eff_kind == "MTL"
            else ("market" if o.eff_price is None else f"LO at {o.eff_price}")
        )
        self._report(o, OrderState.RELEASED, f"released as {native}")

    def _release_stop(self, o: _Order) -> None:
        """An emulated stop's release after ``stop_latency_ns``: it reaches the venue now."""
        o.releasing = False
        if o.state != "working":
            return
        self._release_report(o)
        market = self._markets.get(o.instrument)
        if market is None or self._halted(o.instrument, market, self._now()):
            return
        self._match_arrival(o, market)

    def _mtl(self, o: _Order, market: _Market) -> None:
        """Market-to-limit: take the best opposing level; the remainder becomes a limit order at
        that price or where the venue puts it (``MarketRules.mtl_rest_price``), which takes the
        levels it reaches and rests."""
        levels = self._levels(o, market)
        if not levels:
            return
        price, size = levels[0]
        qty = o.remaining if size is None else min(o.remaining, size)
        if qty > 0 and not self._fill(o, qty, price, "taker", book=market):
            return
        if o.state == "working" and o.remaining > 0:
            rules = self._resolve(o.instrument)
            reference = self._reference.get(o.instrument)
            limits = None if reference is None else rules.limits(reference)
            o.eff_kind = "limit"
            o.eff_price = rules.mtl_rest_price(o.request.side, price, limits)
            self._take(o, market, levels[1:])
            if o.state == "working":
                self._rest(o, market)

    def _match_arrival(self, o: _Order, market: _Market) -> None:
        tif = o.request.time_in_force
        if o.kind == "MTL":
            self._mtl(o, market)
            if tif in ("ioc", "fok") and o.state == "working":
                self._finish(o, OrderState.CANCELED, f"{tif} remainder canceled")
            return
        if tif == "fok" and self._available(o, market) < o.remaining:
            self._finish(o, OrderState.CANCELED, "fok: displayed liquidity is insufficient")
            return
        self._take(o, market)
        if o.state != "working":
            return
        if o.kind == "limit":
            self._rest(o, market)
        if tif in ("ioc", "fok") and o.state == "working":
            self._finish(o, OrderState.CANCELED, f"{tif} remainder canceled")

    # -- liquidity --------------------------------------------------------------------

    def _levels(self, o: _Order, market: _Market) -> list[tuple[Decimal, Decimal | None]]:
        """Opposing prices available to ``o`` as ``(price, size)``; ``None`` size = unlimited."""
        side = o.request.side.opposite
        if market.depth is not None:
            levels = market.depth.levels(side)
            if levels:
                return [(lv.price, lv.size) for lv in levels]
        top = market.ask if o.request.side is Side.BUY else market.bid
        if top is not None:
            size = market.ask_size if o.request.side is Side.BUY else market.bid_size
            return [(top, size if self.respect_top_size else None)]
        if market.last is not None:
            return [(market.last, None)]
        return []

    def _acceptable(self, o: _Order, price: Decimal) -> bool:
        if o.kind != "limit":
            return True
        limit = o.price
        assert limit is not None
        return price <= limit if o.request.side is Side.BUY else price >= limit

    def _available(self, o: _Order, market: _Market) -> Decimal:
        total = _ZERO
        for price, size in self._levels(o, market):
            if not self._acceptable(o, price):
                break
            if size is None:
                return o.remaining
            total += size
        return total

    def _take(
        self,
        o: _Order,
        market: _Market,
        levels: list[tuple[Decimal, Decimal | None]] | None = None,
    ) -> None:
        """Take ``levels`` (default: everything displayed) up to the order's limit."""
        for price, size in self._levels(o, market) if levels is None else levels:
            if o.state != "working" or o.remaining == 0 or not self._acceptable(o, price):
                break
            qty = o.remaining if size is None else min(o.remaining, size)
            if qty > 0:
                self._fill(o, qty, price, "taker", book=market)

    def _level_size(self, o: _Order, market: _Market) -> Decimal:
        """Displayed size at the order's price (0 where it improves the best price)."""
        side, price = o.request.side, o.price
        assert price is not None
        if market.depth is not None:
            return market.depth.size_at(side, price)
        if side is Side.BUY and market.bid == price:
            return market.bid_size
        if side is Side.SELL and market.ask == price:
            return market.ask_size
        return _ZERO

    def _rest(self, o: _Order, market: _Market) -> None:
        level = self._level_size(o, market)
        o.q = _QState()
        self._queue.new_order(o.q, float(level / self._unit_of(o.instrument)))  # type: ignore[arg-type]
        o.level_seen = level

    def _qstate(self, o: _Order) -> _QState:
        if o.q is None:  # arrived before any price: nothing was ahead of it
            o.q = _QState()
            self._queue.new_order(o.q, 0.0)  # type: ignore[arg-type]
        return o.q

    def _consume(self, o: _Order, market: _Market, price: Decimal, qty: Decimal) -> None:
        """Remove ``qty`` taken at ``price`` from the displayed liquidity until the next update."""
        if not self.consume_liquidity or qty <= 0:
            return
        buy = o.request.side is Side.BUY
        depth = market.depth
        if depth is not None:
            levels = depth.asks if buy else depth.bids
            if price in levels:
                left = levels[price] - qty
                if left > 0:
                    levels[price] = left
                else:
                    del levels[price]
                market.sync_from_depth()
                return
        if buy and market.ask == price:
            market.ask_size = max(_ZERO, market.ask_size - qty)
        elif not buy and market.bid == price:
            market.bid_size = max(_ZERO, market.bid_size - qty)

    def _settle_cap(self, o: _Order, qty: Decimal) -> Decimal:
        """Tick path of T+n: the quantity of a sell that may fill now.  A plain sell of unsettled
        shares is rejected; a triggered exit (stop, take-profit, reduce-only, contingent child)
        is trimmed to the settled quantity and stays pending until the rest settles."""
        req = o.request
        acct = self._accounting
        if req.side is not Side.SELL or acct is None:
            return qty
        held = acct.quantity(req.instrument)
        if held <= 0:
            return qty
        rules = self._resolve(req.instrument)
        if rules.settlement_days == 0 or rules.sell_unsettled:
            return qty
        settled = acct.settled_quantity(req.instrument)
        sold = min(qty, held)
        if sold <= settled:
            return qty
        spec = o.spec
        exit_like = req.order_type in CONDITIONAL_ORDER_TYPES or (
            spec is not None
            and (
                spec.reduce_only
                or (spec.contingency is not None and spec.contingency.parent_id is not None)
            )
        )
        why = (
            f"selling {sold} but only {max(settled, _ZERO)} shares are settled "
            f"(T+{rules.settlement_days} on {rules.id})"
        )
        if not exit_like:
            self._finish(o, OrderState.REJECTED, why)
            return _ZERO
        if not o.settle_noted:
            o.settle_noted = True
            now = self._now()
            self._emit(
                LogEvent(
                    ts_event=now,
                    ts_init=now,
                    level="warning",
                    message=f"exit pending until settled: {why}",
                    source=self.name,
                    data={"client_order_id": req.client_order_id},
                )
            )
        return min(qty, settled) if settled > 0 else _ZERO

    # -- fills ------------------------------------------------------------------------

    def _fee(
        self, instrument: str, side: Side, qty: Decimal, price: Decimal, *, maker: bool = False
    ) -> Decimal:
        if self._fee_model is not None:
            return self._fee_model(instrument, side, qty, price)
        rules = self._resolve(instrument)
        return rules.fees.fee(side, qty, price, rules.multiplier, maker=maker)

    def _violation(
        self,
        instrument: str,
        side: Side,
        qty: Decimal,
        price: Decimal,
        fee: Decimal,
        clock: SymbolClock | None = None,
        *,
        reduce: bool = False,
        acct: Accounting | None = None,
        hedge: HedgeBook | None = None,
    ) -> str:
        """The bar engine's per-fill rules; ``clock`` (bar path) adds the venue's own: no shorting
        where the rules forbid it and unsettled / unlisted shares cannot be sold.  Under hedging a
        ``reduce`` fill closes a leg and anything else opens or adds to one.  ``acct`` / ``hedge``
        give a trial ledger (a basket's dry run); the default is the live one."""
        acct = self._accounting if acct is None else acct
        hedge = self._hedge if hedge is None else hedge
        assert acct is not None
        rules = None if clock is None else clock.rules
        sell = side is Side.SELL
        if hedge is None:
            before = acct.quantity(instrument)
            after = before + qty * side.sign
            grows, opens_short, held_long, sells_long = (
                abs(after) > abs(before),
                after < 0,
                before,
                sell,
            )
        else:
            grows, opens_short = not reduce, sell and not reduce
            held_long, sells_long = hedge.legs(instrument)[0], sell and reduce
        if opens_short and rules is not None and not rules.allow_short:
            return f"short selling not allowed on {rules.id}"
        if opens_short and not self.allow_short:
            return "short selling disabled"
        if sells_long and held_long > 0 and clock is not None and clock.has_locks:
            sold = min(qty, held_long)
            sellable = clock.sellable(held_long)
            if sold > sellable:
                return clock.lock_reason(sold, sellable)
        if not grows or self.max_leverage is None:
            return ""
        equity, _ = acct.trial_fill(instrument, side, qty, price, fee)
        required = self._requirement_after(instrument, side, qty, price, acct, hedge)
        if equity <= 0 or required > self.max_leverage * equity:
            return "leverage limit exceeded"
        return ""

    def _requirement_after(
        self,
        instrument: str,
        side: Side,
        qty: Decimal,
        price: Decimal,
        acct: Accounting,
        hedge: HedgeBook | None,
    ) -> Decimal:
        """Collateral after the fill: full notional, or ``margin`` x notional for margined rules
        (equal to the gross exposure when no instrument is margined).  Under hedging the notional
        is the gross of both legs."""
        total = _ZERO
        if hedge is None:
            for position in acct.positions():
                if position.instrument == instrument:
                    continue
                margin = self._resolve(position.instrument).margin
                value = abs(position.market_value)
                total += value if margin is None else margin * value
        else:
            for symbol in hedge.symbols():
                mark = acct.mark_of(symbol)
                if symbol == instrument or mark is None:
                    continue
                rules = self._resolve(symbol)
                value = hedge.gross(symbol) * mark * rules.multiplier
                total += value if rules.margin is None else rules.margin * value
        rules = self._resolve(instrument)
        if hedge is None:
            held = abs(acct.quantity(instrument) + qty * side.sign)
        else:
            held = hedge.gross(instrument) + qty
        notional = held * price * rules.multiplier
        return total + (notional if rules.margin is None else rules.margin * notional)

    def _fill(
        self,
        o: _Order,
        qty: Decimal,
        price: Decimal,
        liquidity: str,
        fee: Decimal | None = None,
        clock: SymbolClock | None = None,
        book: _Market | None = None,
        took: Decimal | None = None,
    ) -> Decimal:
        """Execute up to ``qty`` at ``price``; returns the quantity filled (zero if the fill was
        refused: the order was rejected or cancelled, or a T+n exit is still pending).  With
        ``book`` the taken size leaves the displayed liquidity (``took`` = the price taken)."""
        req = o.request
        if o.spec is not None and o.spec.reduce_only:
            if self._hedge is not None:
                reducible = self._hedge.reducible(req.instrument, req.side)
            else:
                held = self._accounting.quantity(req.instrument) if self._accounting else _ZERO
                reducible = held if req.side is Side.SELL else -held
            if reducible <= 0:
                self._finish(
                    o, OrderState.CANCELED, "reduce-only order cancelled: no position to reduce"
                )
                return _ZERO
            qty = min(qty, reducible)
        if clock is None:
            qty = self._settle_cap(o, qty)
            if qty <= 0:
                return _ZERO
        if fee is None:
            fee = self._fee(req.instrument, req.side, qty, price, maker=liquidity == "maker")
        reduce = o.spec is not None and o.spec.reduce_only
        reason = self._violation(req.instrument, req.side, qty, price, fee, clock, reduce=reduce)
        if reason:
            self._finish(o, OrderState.REJECTED, reason)
            return _ZERO
        now = self._now()
        o.remaining -= qty
        self.fills += 1
        self._book_legs(o, qty, price, fee)
        if book is not None:
            self._consume(o, book, price if took is None else took, qty)
        self._send(
            o,
            FillEvent(
                ts_event=self._stamp(now),
                ts_init=now,
                client_order_id=req.client_order_id,
                instrument=req.instrument,
                side=req.side,
                price=price,
                quantity=qty,
                fee=fee,
                liquidity=liquidity,
                trade_id=f"{self._prefix}-T{next(self._trade_ids)}",
            ),
        )
        full = o.remaining == 0
        actions = self._contingency.on_fill(
            req.client_order_id, qty, o.total - o.remaining, full, reduce_only=reduce
        )
        if full:
            self._finish(o, OrderState.FILLED, "")
        else:
            self._report(o, OrderState.PARTIALLY_FILLED, "")
        if actions:
            self._apply(actions, price)
        return qty

    # -- tick events ------------------------------------------------------------------

    def _market(self, instrument: str) -> _Market:
        market = self._markets.get(instrument)
        if market is None:
            market = self._markets[instrument] = _Market()
        return market

    def _on_trade(self, event: TradeTick) -> None:
        if event.off_book:  # a put-through or odd lot fills no order of the book
            return
        market = self._market(event.instrument)
        price, size = event.price, event.size
        market.last = price
        ts = event.ts_event
        if not self._halted(event.instrument, market, ts):
            for o in self._working(event.instrument):
                if o.state != "working" or o.x_arrive > ts:
                    continue  # (an order is never filled by an event older than its arrival)
                if o.kind == "limit":
                    self._trade_vs_limit(o, price, size)
                elif o.kind in _AUCTION_TYPES:
                    self._auction_print(o, price, ts if self._exchange else event.ts_init)
                elif o.kind == "market" or o.kind == "MTL":
                    # a print better than the quoted opposite side went to someone else; the
                    # next book update serves the order. A print at or through the quote (or
                    # with no quote) is liquidity the order could have taken.
                    buy = o.request.side is Side.BUY
                    opposite = market.ask if buy else market.bid
                    if opposite is None or (price >= opposite if buy else price <= opposite):
                        self._fill(o, o.remaining, price, "taker")
                elif o.kind in _TRIGGER_KINDS or o.kind in _TRAIL_KINDS:
                    self._check_trigger(o, market)

    def _trade_vs_limit(self, o: _Order, price: Decimal, size: Decimal) -> None:
        limit = o.price
        assert limit is not None
        buy = o.request.side is Side.BUY
        through = price < limit if buy else price > limit
        if through:
            self._fill(o, o.remaining, limit, "maker")
        elif price == limit:
            q = self._qstate(o)
            queue = self._queue
            unit = self._unit_of(o.instrument)
            queue.on_trade(q, float(size / unit))  # type: ignore[arg-type]
            executable = queue.filled_lots(q)  # type: ignore[arg-type]
            if executable > 0:
                q.front = 0.0  # hftbacktest ``is_filled``: the queue is exhausted on execution
                self._fill(o, min(o.remaining, executable * unit), limit, "maker")

    def _auction_print(self, o: _Order, price: Decimal, ts: int) -> None:
        phase = self._resolve(o.instrument).calendar.phase_at(from_ns(ts))
        if o.kind == "ATO":
            if phase is Phase.CONTINUOUS:
                self._fill(o, o.remaining, price, "auction")
            elif phase in _ATO_MISSED:
                self._finish(o, OrderState.EXPIRED, "ATO missed the opening auction")
        elif phase in _ATC_PRINT:
            self._fill(o, o.remaining, price, "auction")

    def _on_quote(self, event: QuoteTick) -> None:
        market = self._market(event.instrument)
        market.bid, market.bid_size = event.bid, event.bid_size
        market.ask, market.ask_size = event.ask, event.ask_size
        market.quote_ts = event.ts_event
        if market.depth is not None:
            market.quote_onto_depth()
        self._after_book_update(event.instrument, market, event.ts_event)

    def _on_book(self, event: BookSnapshot | BookDelta) -> None:
        market = self._market(event.instrument)
        if market.depth is None:
            market.depth = OrderBook()
        if type(event) is BookSnapshot:
            market.depth.apply_snapshot(event)  # type: ignore[arg-type]
        else:
            market.depth.apply_delta(event)  # type: ignore[arg-type]
        if market.quote_ts > event.ts_event:  # the last quote is newer: it holds the touch
            market.quote_onto_depth()
        else:
            market.sync_from_depth()
        self._after_book_update(event.instrument, market, event.ts_event)

    def _after_book_update(self, instrument: str, market: _Market, ts: int) -> None:
        if self._halted(instrument, market, ts):
            return
        for o in self._working(instrument):
            if o.state != "working" or o.x_arrive > ts:
                continue
            if o.kind == "market":
                self._take(o, market)
            elif o.kind == "MTL":
                self._mtl(o, market)
            elif o.kind == "limit":
                self._limit_vs_book(o, market)
            elif o.kind in _TRIGGER_KINDS or o.kind in _TRAIL_KINDS:
                self._check_trigger(o, market)

    def _limit_vs_book(self, o: _Order, market: _Market) -> None:
        limit = o.price
        assert limit is not None
        if o.request.side is Side.BUY:
            touch, touch_size, opposite, opposite_size = (
                market.bid,
                market.bid_size,
                market.ask,
                market.ask_size,
            )
        else:
            touch, touch_size, opposite, opposite_size = (
                market.ask,
                market.ask_size,
                market.bid,
                market.bid_size,
            )
        if opposite is not None and self._acceptable(o, opposite):
            qty = min(o.remaining, opposite_size) if self.respect_top_size else o.remaining
            if qty > 0:
                self._fill(o, qty, limit, "maker", book=market, took=opposite)
            return
        if market.depth is not None:
            shown: Decimal | None = market.depth.size_at(o.request.side, limit)
        else:
            shown = touch_size if touch == limit else None
        if shown is not None and shown != o.level_seen:
            unit = self._unit_of(o.instrument)
            self._queue.on_depth(  # type: ignore[arg-type]
                self._qstate(o),
                float(o.level_seen / unit),
                float(shown / unit),
            )
            o.level_seen = shown

    def _on_status(self, event: StatusEvent) -> None:
        market = self._market(event.instrument)
        market.status = event.status
        if event.reference is not None or event.floor is not None:
            self._reference[event.instrument] = event.reference
        if event.status is InstrumentStatus.CLOSED:
            for o in self._working(event.instrument):
                if o.request.time_in_force == "day":
                    self._finish(o, OrderState.EXPIRED, "day order expired at close")

    # -- bar events -------------------------------------------------------------------

    def _instrument(self, instrument: str, rules: MarketRules) -> LadderInstrument:
        """``instrument`` on the tick ladder and board lot of ``rules``, as the bar engine prices
        it."""
        known = self._instruments.get(instrument)
        if known is not None and known[0] is rules:
            return known[1]
        venue, symbol = split_instrument(instrument)
        plain = Instrument(
            symbol=symbol,
            currency=rules.currency,
            tick_size=min(tick for _, tick in rules.ticks.steps),
            lot_size=rules.lot_size,
            multiplier=rules.multiplier,
            venue=venue,
        )
        found = on_ladder(plain, rules.ticks, rules.lot_size)
        self._instruments[instrument] = (rules, found)
        return found

    def _clock_for(self, event: BarEvent) -> SymbolClock:
        """The instrument's venue clock (made at its first bar); its rules follow the bar date."""
        clock = self._clocks.get(event.instrument)
        if clock is None:
            source = self._rules_of(event.instrument)
            latest = latest_rules(source)
            clock = self._clocks[event.instrument] = SymbolClock(
                latest,
                _interval_ns(event.interval) >= DAILY_GAP_NS,
                book=source if isinstance(source, Rulebook) else None,
                windows=bool(latest.calendar.regular),  # an always-open venue has no windows
            )
        return clock

    def _on_bars(self, bars: list[BarEvent]) -> None:
        ts = bars[0].ts_init
        by_instrument = {b.instrument: b for b in bars}
        guard = self._bar_model.guard
        for event in bars:  # venue state follows every bar, orders or not
            bar = self._bar_of(event)
            guard.observe(bar.symbol, bar.volume)
            clock = self._clock_for(event)
            clock.advance(bar)
            clock.finish(bar)
            self._last_close[event.instrument] = event.close
        self._bar_seen.update(by_instrument)
        acct = self._accounting
        assert acct is not None
        eligible: list[_Order] = []
        for instrument, orders in self._by_instrument.items():
            market = self._markets.get(instrument)
            if market is not None and market.has_price:
                continue
            if instrument not in self._bar_seen:
                continue
            intraday = not self._clocks[instrument].daily
            for o in list(orders):  # good-till-date orders end at the first bar after expiry
                expiry = None if o.spec is None else o.spec.expire_ts_ns
                if o.state == "working" and expiry is not None and ts > expiry:
                    self._finish(o, OrderState.EXPIRED, f"gtd order expired at {expiry}")
                elif (
                    intraday
                    and o.request.time_in_force == "day"
                    and o.state == "working"
                    and not o.held
                    and o.ready + o.entry_ns < ts
                ):
                    end = self._day_end(o, ts, instrument in by_instrument)
                    if end is not None and ts > end:
                        self._finish(o, OrderState.EXPIRED, "day order expired")
            eligible += [
                o
                for o in orders
                if o.state == "working" and not o.held and o.ready + o.entry_ns < ts
            ]
        ranked = self._ranked(eligible, by_instrument)
        used: dict[str, Decimal] = {}
        groups: set[str] = set()
        for o in ranked:
            if o.state != "working" or o.held:
                continue  # canceled by a callback earlier in this timestamp
            link = None if o.spec is None else o.spec.basket
            if link is not None and link.all_or_none:
                if link.group_id not in groups:  # the group runs once, at its first leg
                    groups.add(link.group_id)
                    self._run_basket(link, by_instrument, used, ts)
            else:
                bar = by_instrument.get(o.instrument)
                if bar is not None:
                    self._bar_attempt(o, bar, used)
            if o.state == "working" and o.request.time_in_force not in ("gtc", "gtd"):
                if o.request.time_in_force == "day":
                    end = o.day_end
                    if self._clocks[o.instrument].daily or (end is not None and ts >= end):
                        self._finish(o, OrderState.EXPIRED, "day order expired")
                else:
                    self._finish(
                        o, OrderState.CANCELED, f"{o.request.time_in_force} remainder cancelled"
                    )
        self._fold_trailing(ts, by_instrument)
        self._warn_bars()

    def _day_end(self, o: _Order, ts: int, printed: bool) -> int | None:
        """When an eligible intraday DAY order's trading day ends, fixed once known (the engine's
        rule, from the time the order reached the venue; ``printed``: its instrument has a bar at
        ``ts``)."""
        if o.day_end is None:
            o.day_end = day_order_end(
                self._clocks[o.instrument],
                _BAR_TYPES.get(o.request.order_type, OrderType.MARKET),
                o.ready + o.entry_ns,
                ts if printed else None,
            )
        return o.day_end

    def zero_volume(self) -> dict[str, object]:
        """Fill attempts refused on zero-volume bars per symbol (``refused``) and the symbols
        whose bars never showed volume and were filled anyway (``volume_unknown``); empty if
        neither happened."""
        guard = self._bar_model.guard
        if not guard.refused and not guard.unknown:
            return {}
        return {"refused": dict(guard.refused), "volume_unknown": sorted(guard.unknown)}

    def _warn_bars(self) -> None:
        """One warning per run for each kind of doubtful bar fill."""
        guard = self._bar_model.guard
        for kind, found, note in (
            ("refused", guard.refused, guard.refused_note),
            ("unknown", guard.unknown, guard.unknown_note),
            ("exceeded", guard.exceeded, guard.exceeded_note),
            ("at_limit", guard.at_limit, guard.at_limit_note),
            ("averaged", guard.averaged, guard.averaged_note),
        ):
            if kind in self._bar_warned or not found:
                continue
            self._bar_warned.add(kind)
            now = self._now()
            self._emit(
                LogEvent(
                    ts_event=now,
                    ts_init=now,
                    level="warning",
                    message=note(),
                    source=self.name,
                    data={"symbols": ",".join(sorted(found))},
                )
            )

    def _ranked(self, eligible: list[_Order], by_instrument: dict[str, BarEvent]) -> list[_Order]:
        """Position-reducing orders first, then by creation order; the members of a linked group
        keep their slots but act in the intrabar policy's order (as in the bar engine)."""
        acct = self._accounting
        assert acct is not None

        def base(o: _Order) -> tuple:
            return (self._adds_risk(o), o.seq)

        if not self._linked:
            return sorted(eligible, key=base)

        def rank(o: _Order) -> tuple:
            event = by_instrument.get(o.instrument)
            if event is None or o.bo is None:
                return (9, 0, 9, o.seq)
            work = o.bo.effective
            return (
                *ord_.intrabar_rank(work, o.cond, self._bar_of(event), self.policy.intrabar),
                o.seq,
            )

        return ord_.sequence(
            eligible,
            base,
            lambda o: None if o.bo is None else ord_.group_id(o.bo.order),
            rank,
        )

    def _fold_trailing(self, ts: int, by_instrument: dict[str, BarEvent]) -> None:
        """Fold each completed bar into the trailing stops of its instrument (after the checks)."""
        for instrument, event in by_instrument.items():
            for o in self._by_instrument.get(instrument, ()):
                if (
                    o.kind in _TRAIL_KINDS
                    and o.bo is not None
                    and not o.triggered
                    and not o.bo.triggered
                    and not o.held
                    and o.state == "working"
                    and ts >= o.trail_since
                ):
                    clock = self._clock_for(event)
                    assert clock.rules is not None
                    inst = self._instrument(instrument, clock.rules)
                    ord_.update_trail(o.bo.order, o.cond, self._bar_of(event), inst)

    def _cache_close(self, instrument: str) -> Decimal | None:
        return self._last_close.get(instrument)

    @staticmethod
    def _bar_of(event: BarEvent) -> Bar:
        _, symbol = split_instrument(event.instrument)
        return Bar(
            symbol, event.ts_init, event.open, event.high, event.low, event.close, event.volume
        )

    def _venue_allows(self, o: _Order, kind: OrderType, clock: SymbolClock) -> bool:
        """The bar engine's venue gate: fill window, one-time order check, locked limits (a
        negotiated order needs no board liquidity, so a locked bar does not stop it).  On a date
        the rulebook suspends (``clock.halt``) the order is rejected with that reason."""
        rules = clock.rules
        assert rules is not None
        req = o.request
        if not clock.accepts(kind):
            if clock.halt is not None:
                self._finish(o, OrderState.REJECTED, clock.halt)
            return False
        if not o.checked:
            o.checked = True
            self._bar_model.guard.ordered(split_instrument(o.instrument)[1], rules)
            if req.order_type == "NEGOTIATED":
                assert req.price is not None
                reason = self._boards.negotiated_issue(req.quantity, req.price, rules, clock)
            else:
                reason = rules.check_order(
                    req.side, req.quantity, req.price, clock.reference, wide=clock.wide
                )
            if reason:
                self._finish(o, OrderState.REJECTED, reason)
                return False
        if req.order_type == "NEGOTIATED":
            return True
        return not (clock.locked_up if req.side is Side.BUY else clock.locked_down)

    def _bar_attempt(self, o: _Order, event: BarEvent, used: dict[str, Decimal]) -> None:
        clock = self._clock_for(event)
        bar = self._bar_of(event)
        symbol = bar.symbol
        model = self._bar_model.slippage
        if isinstance(model, TransientImpact):
            previous = model.checkpoint(symbol)
            remaining = o.remaining
            self._try_bar(o, bar, event, clock, used)
            if o.remaining == remaining:
                model.restore(symbol, previous)
        else:
            self._try_bar(o, bar, event, clock, used)

    def _try_bar(
        self, o: _Order, bar: Bar, event: BarEvent, clock: SymbolClock, used: dict[str, Decimal]
    ) -> None:
        req = o.request
        rules = clock.rules
        assert rules is not None
        symbol = bar.symbol
        if o.bo is not None:
            self._planned_attempt(o, o.bo, bar, event, clock, used)
            return
        limit = req.price if req.order_type in ("limit", "NEGOTIATED") else None
        kind = _BAR_TYPES.get(req.order_type, OrderType.MARKET)
        if not self._venue_allows(o, kind, clock):
            return
        instrument = self._instrument(req.instrument, rules)
        order = Order(
            o.seq,
            symbol,
            req.side,
            o.remaining,
            kind,
            limit,
            TimeInForce(req.time_in_force),
            o.ts_submit,
        )
        key = self._boards.volume_key(order, rules)
        spent = used.get(key, _ZERO)
        fill = self._bar_execute(order, o.remaining, bar, instrument, spent, clock)
        if fill is None:
            return
        self._bar_book(o, fill, bar, clock, used, spent, key)

    def _bar_execute(
        self,
        order: Order,
        quantity: Decimal,
        bar: Bar,
        instrument: Instrument,
        spent: Decimal,
        clock: SymbolClock,
        *,
        reference: Decimal | None = None,
        fixed: tuple[Decimal, Liquidity] | None = None,
        trial: BarExecutionModel | None = None,
    ) -> Fill | None:
        """Quote a plain order on the main board, or on its own board (PLO, negotiated, odd lot)."""
        boards = self._boards
        if order.type in SPECIAL_TYPES or (
            boards.active
            and reference is None
            and fixed is None
            and boards.is_odd(order, clock.rules)
        ):
            return boards.fill(order, quantity, bar, instrument, clock, spent)
        return (trial or self._bar_model).execute(
            order, quantity, bar, instrument, spent, reference=reference, fixed=fixed
        )

    def _bar_fee(
        self,
        req: OrderRequest,
        quantity: Decimal,
        price: Decimal,
        model_fee: Decimal,
        rules: MarketRules,
    ) -> Decimal:
        if self._fee_model is not None:
            return self._fee_model(req.instrument, req.side, quantity, price)
        if self._default_bar_cost:  # price the fill with the rules in force on the bar date
            return rules.fees.fee(req.side, quantity, price, rules.multiplier)
        return model_fee

    def _bar_book(
        self,
        o: _Order,
        fill: Fill,
        bar: Bar,
        clock: SymbolClock,
        used: dict[str, Decimal],
        spent: Decimal,
        key: str,
    ) -> bool:
        req = o.request
        rules = clock.rules
        assert rules is not None
        auction = req.order_type in _AUCTION_TYPES or req.order_type == "PLO"
        liquidity = "auction" if auction else _LIQUIDITY[fill.liquidity]
        fee = self._bar_fee(req, fill.quantity, fill.price, fill.fee, rules)
        before = self._accounting.quantity(req.instrument) if self._accounting else _ZERO
        quantity = self._fill(o, fill.quantity, fill.price, liquidity, fee, clock)
        if not quantity:
            return False
        if req.side is Side.BUY:
            covered = min(quantity, -before) if before < 0 else _ZERO
            clock.record_buy(quantity - covered)
        used[key] = spent + quantity
        if key == bar.symbol:
            guard = self._bar_model.guard
            guard.booked(key, spent, used[key], bar.volume)
            guard.limit_fill(fill, clock.day_limits())
        return True

    def _planned_attempt(
        self,
        o: _Order,
        bo: BarOrder,
        bar: Bar,
        event: BarEvent,
        clock: SymbolClock,
        used: dict[str, Decimal],
    ) -> None:
        """Bar path of conditional / extended orders: the same shared plan as the bar engine."""
        req = o.request
        rules = clock.rules
        assert rules is not None
        window = _BAR_TYPES.get(req.order_type, OrderType.MARKET)
        if not clock.accepts(window):
            if clock.halt is not None:
                self._finish(o, OrderState.REJECTED, clock.halt)
            return
        if not o.checked:
            o.checked = True
            self._bar_model.guard.ordered(bar.symbol, rules)
            spec = o.spec
            limit = o.shown_price if req.order_type in _LIMIT_KINDS else None
            if req.order_type == "NEGOTIATED":
                assert limit is not None
                reason = self._boards.negotiated_issue(o.total, limit, rules, clock)
            else:
                reason = rules.check_order(
                    req.side, o.total, limit, clock.reference, wide=clock.wide
                )
            if reason is None and spec is not None and spec.trigger_price is not None:
                why = rules.check_order(
                    req.side, o.total, spec.trigger_price, clock.reference, wide=clock.wide
                )
                reason = f"trigger {why}" if why else None
            if reason:
                self._finish(o, OrderState.REJECTED, reason)
                return
        locked = req.order_type != "NEGOTIATED" and (
            clock.locked_up if req.side is Side.BUY else clock.locked_down
        )
        instrument = self._instrument(req.instrument, rules)
        acct = self._accounting
        assert acct is not None
        position = acct.quantity(req.instrument)
        if self._hedge is not None:  # a reduce-only order sees the leg it would close
            reducible = self._hedge.reducible(req.instrument, req.side)
            position = reducible if req.side is Side.SELL else -reducible
        sellable = None
        if req.side is Side.SELL and position > 0 and clock.has_locks:
            sellable = clock.sellable(position)
        plan = ord_.plan_bar(
            bo,
            bar,
            instrument,
            o.remaining,
            self.policy,
            position=position,
            sellable=sellable,
            locked=locked,
            release_mtl=rules.supports_order_type("MTL"),
        )
        o.eff_kind = _kind_name(bo.effective)
        if bo.work is not None:
            o.eff_price = bo.work.limit_price
        self._notes(o, plan.notes)
        if plan.action == "cancel":
            state = (
                OrderState.REJECTED
                if plan.terminal is OrderStatus.REJECTED
                else OrderState.CANCELED
            )
            self._finish(o, state, plan.reason)
            return
        if plan.action == "skip":
            return
        assert plan.order is not None
        if any(st is OrderStatus.TRIGGERED for st, _ in plan.notes):
            o.triggered = True
            if plan.order.limit_price is not None:  # re-check what the emulator released
                why = rules.check_order(
                    req.side, o.remaining, plan.order.limit_price, clock.reference, wide=clock.wide
                )
                if why:
                    self._finish(o, OrderState.REJECTED, f"released order: {why}")
                    return
        key = self._boards.volume_key(bo.order, rules)
        spent = used.get(key, _ZERO)
        fill = self._bar_execute(
            plan.order,
            plan.quantity,
            bar,
            instrument,
            spent,
            clock,
            reference=plan.reference,
            fixed=plan.fixed,
        )
        if fill is None:
            return
        if self._bar_book(o, fill, bar, clock, used, spent, key):
            ord_.after_fill(bo, fill.price, o.remaining, clock.mtl_rest_price)
            o.eff_kind = _kind_name(bo.effective)

    # -- hedging, baskets and reports -----------------------------------------------------

    def _adds_risk(self, o: _Order) -> bool:
        """Whether filling the order in full would enlarge the position (under hedging: whether
        it is not a reduce-only order)."""
        if self._hedge is not None:
            return not (o.spec is not None and o.spec.reduce_only)
        assert self._accounting is not None
        held = self._accounting.quantity(o.instrument)
        return abs(held + o.request.side.sign * o.remaining) > abs(held)

    def legs(self, instrument: str) -> tuple[Decimal, Decimal]:
        """``(long, short)`` of ``instrument``: the hedge book's legs under ``oms="hedging"``,
        else the net position split by sign."""
        if self._hedge is not None:
            return self._hedge.legs(instrument)
        held = self._accounting.quantity(instrument) if self._accounting else _ZERO
        return max(held, _ZERO), max(-held, _ZERO)

    def _book_legs(self, o: _Order, qty: Decimal, price: Decimal, fee: Decimal) -> None:
        """Record a fill in the hedge book and in its basket's leg tally."""
        req = o.request
        if self._hedge is not None:
            self._hedge.apply(
                req.instrument,
                req.side,
                qty,
                price,
                self._resolve(req.instrument).multiplier,
                reduce_only=o.spec is not None and o.spec.reduce_only,
            )
        if o.spec is not None and o.spec.basket is not None:
            self._leg_fills.setdefault(req.client_order_id, []).append(
                (qty * req.side.sign, price, fee)
            )

    def _join_basket(self, o: _Order) -> None:
        assert o.spec is not None and o.spec.basket is not None
        link = o.spec.basket
        members = self._baskets.setdefault(link.group_id, [])
        if len(members) >= link.size:
            raise ValueError(f"basket {link.group_id} already has its {link.size} legs")
        members.append(o)
        self._basket_links[link.group_id] = link

    def _kill_basket(self, legs: list[_Order], reason: str) -> None:
        for o in legs:
            if o.state != "done":
                self._finish(o, OrderState.CANCELED, reason)

    def _run_basket(
        self,
        link: BasketLink,
        by_instrument: dict[str, BarEvent],
        used: dict[str, Decimal],
        ts: int,
    ) -> None:
        """All-or-none basket on one bar, as in the bar engine: the legs are quoted against a
        trial ledger (earlier legs applied, shared volume tallies) and only if each can fill in
        full are the real fills made.  A leg the venue rejects ends the whole basket."""
        group = link.group_id
        members = self._baskets[group]
        live = [m for m in members if m.state != "done"]
        dead = next((m for m in members if m.state == "done" and m.remaining == m.total), None)
        if dead is not None:
            self._kill_basket(
                live, f"basket {group}: leg {dead.request.client_order_id} {dead.label.value}"
            )
            return
        if len(members) < link.size or any(
            m.state != "working"
            or m.held
            or m.ready + m.entry_ns >= ts
            or m.instrument not in by_instrument
            for m in live
        ):
            return
        assert self._accounting is not None
        live.sort(key=lambda m: (self._adds_risk(m), m.seq))
        trial = self._accounting.copy()
        hedge = None if self._hedge is None else self._hedge.copy()
        tally = dict(used)
        model = self._bar_model.basket_trial()
        for o in live:
            req = o.request
            event = by_instrument[o.instrument]
            clock = self._clock_for(event)
            rules = clock.rules
            assert rules is not None
            ended = f"basket {group}: leg {req.client_order_id} rejected"
            kind = _BAR_TYPES.get(req.order_type, OrderType.MARKET)
            if not self._venue_allows(o, kind, clock):
                if o.state == "done":
                    self._kill_basket(live, ended)
                return
            bar = self._bar_of(event)
            limit = req.price if req.order_type in ("limit", "NEGOTIATED") else None
            instrument = self._instrument(req.instrument, rules)
            order = Order(
                o.seq,
                split_instrument(req.instrument)[1],
                req.side,
                o.remaining,
                kind,
                limit,
                TimeInForce(req.time_in_force),
                o.ts_submit,
            )
            key = self._boards.volume_key(order, rules)
            spent = tally.get(key, _ZERO)
            fill = self._bar_execute(order, o.remaining, bar, instrument, spent, clock, trial=model)
            if fill is None or fill.quantity < o.remaining:
                return
            fee = self._bar_fee(req, fill.quantity, fill.price, fill.fee, rules)
            why = self._violation(
                req.instrument,
                req.side,
                fill.quantity,
                fill.price,
                fee,
                clock,
                acct=trial,
                hedge=hedge,
            )
            if why:
                self._finish(o, OrderState.REJECTED, why)
                self._kill_basket(live, ended)
                return
            now = self._now()
            trial.apply_fill(
                FillEvent(
                    ts_event=now,
                    ts_init=now,
                    client_order_id=req.client_order_id,
                    instrument=req.instrument,
                    side=req.side,
                    price=fill.price,
                    quantity=fill.quantity,
                    fee=fee,
                )
            )
            if hedge is not None:
                hedge.apply(
                    req.instrument,
                    req.side,
                    fill.quantity,
                    fill.price,
                    rules.multiplier,
                    reduce_only=False,
                )
            tally[key] = spent + fill.quantity
        for o in live:
            self._bar_attempt(o, by_instrument[o.instrument], used)

    def baskets(self) -> tuple[BasketReport, ...]:
        """One report per basket (combined mark-to-market P&L of its fills, net of fees)."""
        status = {
            OrderState.FILLED: "filled",
            OrderState.REJECTED: "rejected",
            OrderState.CANCELED: "cancelled",
            OrderState.EXPIRED: "expired",
        }
        out = []
        for group, members in self._baskets.items():
            legs = []
            for o in members:
                instrument = o.instrument
                mark = self._accounting.mark_of(instrument) if self._accounting else None
                legs.append(
                    BasketLeg(
                        o.seq,
                        split_instrument(instrument)[1],
                        status.get(o.label, "open"),
                        tuple(self._leg_fills.get(o.request.client_order_id, ())),
                        self._resolve(instrument).multiplier,
                        mark,
                    )
                )
            out.append(basket_report(group, self._basket_links[group].all_or_none, legs))
        return tuple(out)


def _kind_name(order: Order) -> str:
    """The venue-side kind string of a (possibly converted) domain order."""
    for name, kind in _BAR_TYPES.items():
        if kind is order.type and name not in ("MOK", "MAK"):
            return name
    return "market"


__all__ = ["FeeModel", "RulesCost", "SimulatedVenue"]
