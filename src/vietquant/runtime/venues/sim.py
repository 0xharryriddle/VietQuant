"""Simulated venue: fills orders against the market data the runtime delivers.

One venue, two matching models chosen **per instrument** by what data it has:

**Bars** (an instrument with no tick price yet).  Exactly the bar engine's model, by reusing
:class:`~vietquant.backtest.execution.BarExecutionModel`: an order is first eligible on the
next bar after it was submitted (``submit_ts + latency_ns < bar.ts``); market orders fill at
the bar open (plus ``slippage``), limit orders when the bar's range reaches the limit
(``min(open, limit)`` for buys), participation caps and FOK as in the engine, DAY/IOC/FOK
orders lapse after the bar that could have filled them.  Fills are stamped with the bar's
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
was submitted (a clock alarm, so it is evaluated against the book as of just before any event
stamped at that instant) and is acknowledged (ACCEPTED) then:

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
  matching pauses while an instrument is ``HALTED``.

Not modelled: market impact on the book (consumed liquidity is not removed), our own queue
priority among our orders, hidden liquidity.  Fees come from the market rules unless
``fee_model`` is given.  ``max_leverage`` / ``allow_short`` reproduce the bar engine's
per-fill risk rules (a violating fill rejects the whole order).
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal

from vietquant.adapters.base import OrderRequest
from vietquant.backtest.execution import BarExecutionModel
from vietquant.backtest.venue import DAILY_GAP_NS, SymbolClock
from vietquant.core.domain import (
    NS_PER_SECOND,
    Bar,
    Instrument,
    Liquidity,
    Order,
    OrderType,
    Side,
    TimeInForce,
    from_ns,
)
from vietquant.markets.base import MarketRules, Phase
from vietquant.markets.rulebook import Rulebook, latest_rules, rules_on
from vietquant.runtime.accounting import Accounting
from vietquant.runtime.cache import OrderBook
from vietquant.runtime.clock import Clock
from vietquant.runtime.events import (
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
_BAR_TYPES = {"market": OrderType.MARKET, "ATO": OrderType.AT_OPEN, "ATC": OrderType.AT_CLOSE}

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


@dataclass(slots=True)
class _Order:
    request: OrderRequest
    seq: int
    ts_submit: int
    remaining: Decimal
    state: str = "inflight"  # inflight -> working -> done
    queue_ahead: Decimal = _ZERO
    venue_id: str = ""
    checked: bool = False  # bar path: the one-time venue check (lot, cap, tick, band) was done

    @property
    def instrument(self) -> str:
        return self.request.instrument

    @property
    def kind(self) -> str:
        return self.request.order_type


class _Market:
    """Tick-level state of one instrument."""

    __slots__ = ("ask", "ask_size", "bid", "bid_size", "depth", "last", "status")

    def __init__(self) -> None:
        self.bid: Decimal | None = None
        self.bid_size = _ZERO
        self.ask: Decimal | None = None
        self.ask_size = _ZERO
        self.last: Decimal | None = None
        self.depth: OrderBook | None = None
        self.status = InstrumentStatus.TRADING

    @property
    def has_price(self) -> bool:
        return self.last is not None or self.bid is not None or self.ask is not None

    def sync_from_depth(self) -> None:
        assert self.depth is not None
        bid, ask = self.depth.best_bid(), self.depth.best_ask()
        self.bid, self.bid_size = (bid.price, bid.size) if bid else (None, _ZERO)
        self.ask, self.ask_size = (ask.price, ask.size) if ask else (None, _ZERO)


class SimulatedVenue:
    """See the module docstring for the matching model."""

    name = "sim"

    def __init__(
        self,
        rules_of: RulesOf,
        *,
        latency_ns: int = 0,
        queue: str = "back",
        respect_top_size: bool = True,
        bar_model: BarExecutionModel | None = None,
        fee_model: FeeModel | None = None,
        max_leverage: Decimal | None = None,
        allow_short: bool = True,
        id_prefix: str = "SIM",
    ) -> None:
        if isinstance(latency_ns, bool) or not isinstance(latency_ns, int) or latency_ns < 0:
            raise ValueError("latency_ns must be a nonnegative integer")
        if queue not in ("back", "front"):
            raise ValueError("queue must be 'back' or 'front'")
        if max_leverage is not None and not max_leverage > 0:
            raise ValueError("max_leverage must be positive")
        self._rules_of = rules_of
        self.latency_ns = latency_ns
        self.queue = queue
        self.respect_top_size = respect_top_size
        self._bar_model = bar_model or BarExecutionModel(cost=RulesCost(rules_of))
        self._default_bar_cost = bar_model is None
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
        self._instruments: dict[tuple[str, Decimal, Decimal], Instrument] = {}
        self._clocks: dict[str, SymbolClock] = {}
        self._seq = itertools.count(1)
        self._venue_ids = itertools.count(1)
        self._trade_ids = itertools.count(1)
        self.fills = 0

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

    def submit(self, request: OrderRequest) -> None:
        if request.client_order_id in self._orders:
            raise ValueError(f"duplicate client order id {request.client_order_id!r}")
        now = self._now()
        order = _Order(request, next(self._seq), now, request.quantity)
        self._orders[request.client_order_id] = order
        self._by_instrument.setdefault(order.instrument, []).append(order)
        if self.latency_ns == 0:
            self._activate(order)
        else:
            assert self._clock is not None
            self._clock.set_alarm(
                f"{self.name}/arrive/{request.client_order_id}",
                now + self.latency_ns,
                lambda _ev, o=order: self._activate(o),
            )

    def cancel(self, client_order_id: str) -> None:
        if self.latency_ns == 0:
            self._cancel_now(client_order_id)
            return
        assert self._clock is not None
        self._clock.set_alarm(
            f"{self.name}/cancel/{client_order_id}",
            self._now() + self.latency_ns,
            lambda _ev, c=client_order_id: self._cancel_now(c),
        )

    def on_market_events(self, events: Sequence[Event]) -> None:
        bars: list[BarEvent] = []
        for event in events:
            kind = type(event)
            if kind is TradeTick:
                self._on_trade(event)  # type: ignore[arg-type]
            elif kind is QuoteTick:
                self._on_quote(event)  # type: ignore[arg-type]
            elif kind is BookSnapshot or kind is BookDelta:
                self._on_book(event)  # type: ignore[arg-type]
            elif kind is StatusEvent:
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

    def _emit(self, event: Event) -> None:
        assert self._sink is not None
        self._sink(event)

    def _order_event(self, o: _Order, state: OrderState, reason: str = "") -> OrderEvent:
        now = self._now()
        req = o.request
        return OrderEvent(
            ts_event=now,
            ts_init=now,
            client_order_id=req.client_order_id,
            instrument=req.instrument,
            state=state,
            side=req.side,
            quantity=req.quantity,
            order_type=req.order_type,
            price=req.price,
            filled=req.quantity - o.remaining,
            venue_order_id=o.venue_id,
            reason=reason,
        )

    def _finish(self, o: _Order, state: OrderState, reason: str) -> None:
        o.state = "done"
        self._by_instrument[o.instrument].remove(o)
        self._emit(self._order_event(o, state, reason))

    def _working(self, instrument: str) -> list[_Order]:
        return [o for o in self._by_instrument.get(instrument, ()) if o.state == "working"]

    def _cancel_now(self, client_order_id: str) -> None:
        o = self._orders.get(client_order_id)
        if o is None or o.state == "done":
            now = self._now()
            self._emit(
                LogEvent(
                    ts_event=now,
                    ts_init=now,
                    level="warning",
                    message="cancel ignored: order is not open at the venue",
                    source=self.name,
                    data={"client_order_id": client_order_id},
                )
            )
            return
        self._finish(o, OrderState.CANCELED, "canceled by request")

    # -- arrival ----------------------------------------------------------------------

    def _activate(self, o: _Order) -> None:
        if o.state != "inflight":
            return
        req = o.request
        rules = self._resolve(req.instrument)
        reason = self._validate(o, rules)
        if reason:
            o.state = "working"  # so _finish can remove it
            self._finish(o, OrderState.REJECTED, reason)
            return
        o.state = "working"
        o.venue_id = f"{self._prefix}-{next(self._venue_ids)}"
        self._emit(self._order_event(o, OrderState.ACCEPTED))
        market = self._markets.get(o.instrument)
        if o.kind in _AUCTION_TYPES or market is None or not market.has_price:
            return  # waits for an auction print, or for bars / the first price
        if market.status is InstrumentStatus.HALTED:
            return
        self._match_arrival(o, market)

    def _validate(self, o: _Order, rules: MarketRules) -> str | None:
        req = o.request
        if req.order_type not in ("market", "limit") and req.order_type not in rules.order_types:
            return f"order type {req.order_type!r} is not supported by {rules.id}"
        if req.order_type == "limit" and req.price is None:
            return "limit order needs a price"
        if req.order_type != "limit" and req.price is not None:
            return f"{req.order_type} order must not carry a price"
        return rules.check_order(
            req.side, req.quantity, req.price, self._reference.get(req.instrument)
        )

    def _match_arrival(self, o: _Order, market: _Market) -> None:
        tif = o.request.time_in_force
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
        limit = o.request.price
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

    def _take(self, o: _Order, market: _Market) -> None:
        for price, size in self._levels(o, market):
            if o.state != "working" or o.remaining == 0 or not self._acceptable(o, price):
                break
            qty = o.remaining if size is None else min(o.remaining, size)
            if qty > 0:
                self._fill(o, qty, price, "taker")

    def _rest(self, o: _Order, market: _Market) -> None:
        if self.queue == "front":
            o.queue_ahead = _ZERO
            return
        side, price = o.request.side, o.request.price
        assert price is not None
        if market.depth is not None:
            o.queue_ahead = market.depth.size_at(side, price)
        elif side is Side.BUY and market.bid == price:
            o.queue_ahead = market.bid_size
        elif side is Side.SELL and market.ask == price:
            o.queue_ahead = market.ask_size
        else:
            o.queue_ahead = _ZERO

    # -- fills ------------------------------------------------------------------------

    def _fee(self, instrument: str, side: Side, qty: Decimal, price: Decimal) -> Decimal:
        if self._fee_model is not None:
            return self._fee_model(instrument, side, qty, price)
        rules = self._resolve(instrument)
        return rules.fees.fee(side, qty, price, rules.multiplier)

    def _violation(
        self,
        instrument: str,
        side: Side,
        qty: Decimal,
        price: Decimal,
        fee: Decimal,
        clock: SymbolClock | None = None,
    ) -> str:
        """The bar engine's per-fill rules; ``clock`` (bar path) adds the venue's own: no shorting
        where the rules forbid it and unsettled / unlisted shares cannot be sold."""
        acct = self._accounting
        assert acct is not None
        before = acct.quantity(instrument)
        after = before + qty * side.sign
        rules = None if clock is None else clock.rules
        if after < 0 and rules is not None and not rules.allow_short:
            return f"short selling not allowed on {rules.id}"
        if after < 0 and not self.allow_short:
            return "short selling disabled"
        if side is Side.SELL and before > 0 and clock is not None and clock.has_locks:
            sold = min(qty, before)
            sellable = clock.sellable(before)
            if sold > sellable:
                return clock.lock_reason(sold, sellable)
        if abs(after) <= abs(before) or self.max_leverage is None:
            return ""
        equity, _ = acct.trial_fill(instrument, side, qty, price, fee)
        required = self._requirement_after(instrument, side, qty, price)
        if equity <= 0 or required > self.max_leverage * equity:
            return "leverage limit exceeded"
        return ""

    def _requirement_after(
        self, instrument: str, side: Side, qty: Decimal, price: Decimal
    ) -> Decimal:
        """Collateral after the fill: full notional, or ``margin`` x notional for margined rules
        (equal to the gross exposure when no instrument is margined)."""
        acct = self._accounting
        assert acct is not None
        total = _ZERO
        for position in acct.positions():
            if position.instrument == instrument:
                continue
            margin = self._resolve(position.instrument).margin
            value = abs(position.market_value)
            total += value if margin is None else margin * value
        rules = self._resolve(instrument)
        notional = abs(acct.quantity(instrument) + qty * side.sign) * price * rules.multiplier
        return total + (notional if rules.margin is None else rules.margin * notional)

    def _fill(
        self,
        o: _Order,
        qty: Decimal,
        price: Decimal,
        liquidity: str,
        fee: Decimal | None = None,
        clock: SymbolClock | None = None,
    ) -> bool:
        """Execute ``qty`` at ``price``; returns False if the fill was refused (order rejected)."""
        req = o.request
        if fee is None:
            fee = self._fee(req.instrument, req.side, qty, price)
        reason = self._violation(req.instrument, req.side, qty, price, fee, clock)
        if reason:
            self._finish(o, OrderState.REJECTED, reason)
            return False
        now = self._now()
        o.remaining -= qty
        self.fills += 1
        self._emit(
            FillEvent(
                ts_event=now,
                ts_init=now,
                client_order_id=req.client_order_id,
                instrument=req.instrument,
                side=req.side,
                price=price,
                quantity=qty,
                fee=fee,
                liquidity=liquidity,
                trade_id=f"{self._prefix}-T{next(self._trade_ids)}",
            )
        )
        if o.remaining == 0:
            o.state = "done"
            self._by_instrument[o.instrument].remove(o)
            self._emit(self._order_event(o, OrderState.FILLED))
        else:
            self._emit(self._order_event(o, OrderState.PARTIALLY_FILLED))
        return True

    # -- tick events ------------------------------------------------------------------

    def _market(self, instrument: str) -> _Market:
        market = self._markets.get(instrument)
        if market is None:
            market = self._markets[instrument] = _Market()
        return market

    def _on_trade(self, event: TradeTick) -> None:
        market = self._market(event.instrument)
        price, size = event.price, event.size
        if market.status is not InstrumentStatus.HALTED:
            for o in self._working(event.instrument):
                if o.state != "working":
                    continue
                if o.kind == "limit":
                    self._trade_vs_limit(o, price, size)
                elif o.kind in _AUCTION_TYPES:
                    self._auction_print(o, price, event.ts_init)
                elif o.kind == "market":
                    self._fill(o, o.remaining, price, "taker")
        market.last = price

    def _trade_vs_limit(self, o: _Order, price: Decimal, size: Decimal) -> None:
        limit = o.request.price
        assert limit is not None
        buy = o.request.side is Side.BUY
        through = price < limit if buy else price > limit
        if through:
            self._fill(o, o.remaining, limit, "maker")
        elif price == limit:
            if size > o.queue_ahead:
                take = min(o.remaining, size - o.queue_ahead)
                o.queue_ahead = _ZERO
                self._fill(o, take, limit, "maker")
            else:
                o.queue_ahead -= size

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
        self._after_book_update(event.instrument, market)

    def _on_book(self, event: BookSnapshot | BookDelta) -> None:
        market = self._market(event.instrument)
        if market.depth is None:
            market.depth = OrderBook()
        if type(event) is BookSnapshot:
            market.depth.apply_snapshot(event)  # type: ignore[arg-type]
        else:
            market.depth.apply_delta(event)  # type: ignore[arg-type]
        market.sync_from_depth()
        self._after_book_update(event.instrument, market)

    def _after_book_update(self, instrument: str, market: _Market) -> None:
        if market.status is InstrumentStatus.HALTED:
            return
        for o in self._working(instrument):
            if o.state != "working":
                continue
            if o.kind == "market":
                self._take(o, market)
            elif o.kind == "limit":
                self._limit_vs_book(o, market)

    def _limit_vs_book(self, o: _Order, market: _Market) -> None:
        limit = o.request.price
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
                self._fill(o, qty, limit, "maker")
            return
        if self.queue == "back" and touch == limit:
            o.queue_ahead = min(o.queue_ahead, touch_size)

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

    def _instrument(self, instrument: str, rules: MarketRules, price: Decimal) -> Instrument:
        tick = rules.ticks.tick(price)
        key = (instrument, tick, rules.lot_size)
        found = self._instruments.get(key)
        if found is None:
            venue, symbol = split_instrument(instrument)
            found = self._instruments[key] = Instrument(
                symbol=symbol,
                currency=rules.currency,
                tick_size=tick,
                lot_size=rules.lot_size,
                multiplier=rules.multiplier,
                venue=venue,
            )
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
        for event in bars:  # venue state follows every bar, orders or not
            bar = self._bar_of(event)
            clock = self._clock_for(event)
            clock.advance(bar)
            clock.finish(bar)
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
            eligible += [
                o for o in orders if o.state == "working" and o.ts_submit + self.latency_ns < ts
            ]

        def adds_risk(o: _Order) -> bool:
            held = acct.quantity(o.instrument)
            return abs(held + o.request.side.sign * o.remaining) > abs(held)

        ranked = sorted(eligible, key=lambda o: (adds_risk(o), o.seq))
        used: dict[str, Decimal] = {}
        for o in ranked:
            if o.state != "working":
                continue  # canceled by a callback earlier in this timestamp
            bar = by_instrument.get(o.instrument)
            if bar is not None:
                self._bar_attempt(o, bar, used)
            if o.state == "working" and o.request.time_in_force != "gtc":
                if o.request.time_in_force == "day":
                    self._finish(o, OrderState.EXPIRED, "day order expired")
                else:
                    self._finish(
                        o, OrderState.CANCELED, f"{o.request.time_in_force} remainder cancelled"
                    )

    @staticmethod
    def _bar_of(event: BarEvent) -> Bar:
        _, symbol = split_instrument(event.instrument)
        return Bar(
            symbol, event.ts_init, event.open, event.high, event.low, event.close, event.volume
        )

    def _venue_allows(self, o: _Order, kind: OrderType, clock: SymbolClock) -> bool:
        """The bar engine's venue gate: fill window, one-time order check, locked limits."""
        rules = clock.rules
        assert rules is not None
        req = o.request
        if not clock.accepts(kind):
            return False
        if not o.checked:
            o.checked = True
            reason = rules.check_order(
                req.side, req.quantity, req.price, clock.reference, wide=clock.wide
            )
            if reason:
                self._finish(o, OrderState.REJECTED, reason)
                return False
        return not (clock.locked_up if req.side is Side.BUY else clock.locked_down)

    def _bar_attempt(self, o: _Order, event: BarEvent, used: dict[str, Decimal]) -> None:
        req = o.request
        clock = self._clock_for(event)
        rules = clock.rules
        assert rules is not None
        symbol = split_instrument(req.instrument)[1]
        bar = self._bar_of(event)
        limit = req.price if req.order_type == "limit" else None
        kind = _BAR_TYPES.get(req.order_type, OrderType.MARKET)
        if limit is not None:
            kind = OrderType.LIMIT
        if not self._venue_allows(o, kind, clock):
            return
        instrument = self._instrument(req.instrument, rules, bar.open)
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
        spent = used.get(req.instrument, _ZERO)
        fill = self._bar_model.execute(order, o.remaining, bar, instrument, spent)
        if fill is None:
            return
        liquidity = "auction" if req.order_type in _AUCTION_TYPES else _LIQUIDITY[fill.liquidity]
        fee = fill.fee
        if self._fee_model is not None:
            fee = self._fee_model(req.instrument, req.side, fill.quantity, fill.price)
        elif self._default_bar_cost:  # price the fill with the rules in force on the bar date
            fee = rules.fees.fee(req.side, fill.quantity, fill.price, rules.multiplier)
        before = self._accounting.quantity(req.instrument) if self._accounting else _ZERO
        if self._fill(o, fill.quantity, fill.price, liquidity, fee, clock):
            if req.side is Side.BUY:
                covered = min(fill.quantity, -before) if before < 0 else _ZERO
                clock.record_buy(fill.quantity - covered)
            used[req.instrument] = spent + fill.quantity


__all__ = ["FeeModel", "RulesCost", "SimulatedVenue"]
