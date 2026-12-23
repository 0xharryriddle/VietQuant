"""Runtime strategy API: one class runs unchanged in backtest, paper and live.

Subclass :class:`Strategy` and override what you need (``on_start``, ``on_trade``, ``on_quote``,
``on_book``, ``on_bar``, ``on_status``, ``on_order``, ``on_fill``, ``on_timer``, ``on_stop``;
``on_instant`` fires once after all events of one timestamp).  Handlers are synchronous.
Actions: :meth:`~Strategy.submit`, :meth:`~Strategy.cancel`, :meth:`~Strategy.subscribe`,
:meth:`~Strategy.set_timer`, :meth:`~Strategy.log`.  State: ``self.cache`` (latest market and
order state), ``self.portfolio`` (the ledger), ``self.clock.now_ns``.

A strategy receives market data for its ``instruments`` (plus anything it ``subscribe``\\ s to;
feeds themselves are configured in the node), and the order/fill events of **its own** orders.
Only the handlers a subclass overrides are wired to the bus, so unused callbacks cost nothing.

:class:`BarStrategyAdapter` runs a :mod:`vietquant.backtest.strategy` bar strategy (the
``vq.Strategy`` used by ``run_backtest_config``) on ``BarEvent``\\ s.  The bar strategy sees the
same ``Context`` API; orders it creates fill, in the simulated venue, at the next bar's open
exactly as in the bar engine.  Differences: ``on_fill`` is called before the current bar has
been appended to the history it sees (fills are produced before the bar is delivered), and
``Context.order*`` needs the venue's rules to round (finest tick of the ladder, lot size).

Example strategies: ``market_maker`` and ``twap_executor``; ``bar:<name>`` selects a bar
strategy.  :func:`make_strategy` builds any of them from a name and params (used by the node).

Names are resolved by :data:`strategies` (slot ``runtime_strategies`` of :mod:`vietquant.layers`):
a :class:`Strategy` subclass registered with :func:`register_strategy`, or installed under the
entry-point group ``vietquant.runtime_strategies``, is built like a built-in.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, MutableMapping, Sequence
from dataclasses import replace
from datetime import date
from decimal import Decimal
from typing import Any, ClassVar, Protocol

from vietquant.backtest.execution import on_ladder
from vietquant.backtest.orders import OrderSpec
from vietquant.backtest.portfolio import Position as BarPosition
from vietquant.backtest.strategy import Context
from vietquant.backtest.strategy import Strategy as BarStrategy
from vietquant.backtest.timeframes import TimeState
from vietquant.core.domain import (
    Bar,
    Contingency,
    ContingencyKind,
    Fill,
    Instrument,
    Liquidity,
    Order,
    OrderType,
    Side,
    TimeInForce,
    from_ns,
)
from vietquant.markets.base import MarketRules, board_quantity
from vietquant.plugins import PluginError, Registry, lazy
from vietquant.runtime.accounting import Accounting
from vietquant.runtime.bus import Bus
from vietquant.runtime.cache import Cache
from vietquant.runtime.clock import Clock
from vietquant.runtime.events import (
    BarEvent,
    BookDelta,
    BookSnapshot,
    Event,
    FillEvent,
    OrderEvent,
    OrderState,
    QuoteTick,
    StatusEvent,
    TimerEvent,
    TradeTick,
    split_instrument,
)
from vietquant.runtime.oms import ManagedOrder

_ZERO = Decimal(0)
_BASE_TYPES = ("market", "limit")
_KINDS: dict[str, tuple[type[Event], ...]] = {
    "trade": (TradeTick,),
    "quote": (QuoteTick,),
    "book": (BookSnapshot, BookDelta),
    "bar": (BarEvent,),
    "status": (StatusEvent,),
}


class StrategyHost(Protocol):
    """What a strategy needs from the runtime (implemented by ``node.Runtime``)."""

    bus: Bus
    cache: Cache
    clock: Clock
    accounting: Accounting

    def submit_order(
        self,
        strategy_id: str,
        instrument: str,
        side: Side,
        quantity: Decimal,
        order_type: str,
        price: Decimal | None,
        time_in_force: str,
        client_order_id: str | None,
        tags: Mapping[str, str] | None,
        spec: OrderSpec | None = None,
    ) -> str: ...

    def cancel_order(self, client_order_id: str, strategy_id: str) -> None: ...

    def deliver_timer(self, event: TimerEvent) -> None: ...

    def modify_order(
        self,
        client_order_id: str,
        strategy_id: str,
        *,
        price: Decimal | None = None,
        quantity: Decimal | None = None,
        trigger_price: Decimal | None = None,
    ) -> bool: ...

    def link_orders(
        self,
        strategy_id: str,
        kind: ContingencyKind,
        client_order_ids: Sequence[str],
        group_id: str,
    ) -> None: ...

    def owner_of(self, client_order_id: str) -> str | None: ...

    def rules(self, instrument: str) -> MarketRules: ...

    def log(self, level: str, message: str, source: str, data: Mapping[str, str]) -> None: ...


def to_decimal(value: Any, name: str) -> Decimal:
    """Exact ``Decimal`` from an int, str or Decimal; floats are rejected (they are inexact)."""
    if isinstance(value, bool) or isinstance(value, float):
        raise TypeError(
            f"{name} must be a Decimal, int or numeric string, not {type(value).__name__}"
        )
    try:
        out = Decimal(value) if not isinstance(value, Decimal) else value
    except Exception:
        raise ValueError(f"{name} must be numeric, got {value!r}") from None
    if not out.is_finite():
        raise ValueError(f"{name} must be finite")
    return out


def _side(value: Side | str) -> Side:
    if isinstance(value, Side):
        return value
    try:
        return Side(str(value).lower())
    except ValueError:
        raise ValueError(f"side must be 'buy' or 'sell', got {value!r}") from None


_AUCTION_ALIASES = {"at_open": "ATO", "moo": "ATO", "at_close": "ATC", "moc": "ATC"}


def _order_type(value: OrderType | str) -> str:
    text = value.value if isinstance(value, OrderType) else str(value)
    lowered = text.lower()
    if lowered in _BASE_TYPES:
        return lowered
    return _AUCTION_ALIASES.get(lowered, text.upper())


class Strategy:
    """Base class of runtime strategies; see the module docstring."""

    name: ClassVar[str] = "strategy"

    def __init__(self, strategy_id: str | None = None, instruments: Sequence[str] = ()) -> None:
        self.id = strategy_id or self.name
        self.instruments = tuple(instruments)
        for instrument in self.instruments:
            split_instrument(instrument)
        self._host: StrategyHost | None = None
        self._timers: set[str] = set()

    # -- callbacks (override) ---------------------------------------------------------

    def on_start(self) -> None:
        """Once, after the runtime and venue are up and before the first event."""

    def on_trade(self, event: TradeTick) -> None: ...

    def on_quote(self, event: QuoteTick) -> None: ...

    def on_book(self, event: BookSnapshot | BookDelta) -> None: ...

    def on_bar(self, event: BarEvent) -> None: ...

    def on_status(self, event: StatusEvent) -> None: ...

    def on_order(self, event: OrderEvent) -> None:
        """State change of one of this strategy's orders (including risk rejections)."""

    def on_fill(self, event: FillEvent) -> None: ...

    def on_timer(self, event: TimerEvent) -> None:
        """``event.name`` is the name given to ``set_timer``."""

    def on_instant(self, ts_ns: int) -> None:
        """After all events stamped ``ts_ns`` were delivered, before time moves on."""

    def on_stop(self) -> None: ...

    # -- state ------------------------------------------------------------------------

    @property
    def host(self) -> StrategyHost:
        if self._host is None:
            raise RuntimeError(f"strategy {self.id!r} is not attached to a runtime")
        return self._host

    @property
    def cache(self) -> Cache:
        return self.host.cache

    @property
    def portfolio(self) -> Accounting:
        return self.host.accounting

    @property
    def clock(self) -> Clock:
        return self.host.clock

    def rules(self, instrument: str) -> MarketRules:
        return self.host.rules(instrument)

    # -- actions ----------------------------------------------------------------------

    def submit(
        self,
        instrument: str,
        side: Side | str,
        quantity: Decimal | int | str,
        order_type: OrderType | str = "market",
        price: Decimal | int | str | None = None,
        tif: TimeInForce | str = "day",
        *,
        client_order_id: str | None = None,
        tags: Mapping[str, str] | None = None,
        spec: OrderSpec | None = None,
    ) -> str:
        """Send an order through the risk engine; returns its client order id.

        ``order_type`` may also be a conditional type (``"STOP"``, ``"STOP_LIMIT"``, ``"MIT"``,
        ``"LIT"``, ``"TRAILING_STOP"``, ``"TRAILING_STOP_LIMIT"``) or ``"MTL"`` / ``"MOK"`` /
        ``"MAK"``; ``spec`` carries its trigger, trail, expiry (``tif="gtd"``), post-only /
        reduce-only flags and contingency links (:class:`~vietquant.backtest.orders.OrderSpec`).
        A rejected order still gets an id; its REJECTED ``OrderEvent`` carries the reason.
        Passing the same ``client_order_id`` again is idempotent (nothing is re-sent)."""
        split_instrument(instrument)
        tif_text = tif.value if isinstance(tif, TimeInForce) else str(tif).lower()
        return self.host.submit_order(
            self.id,
            instrument,
            _side(side),
            to_decimal(quantity, "quantity"),
            _order_type(order_type),
            None if price is None else to_decimal(price, "price"),
            tif_text,
            client_order_id,
            tags,
            spec,
        )

    def cancel(self, client_order_id: str) -> None:
        self.host.cancel_order(client_order_id, self.id)

    def modify(
        self,
        client_order_id: str,
        *,
        price: Decimal | int | str | None = None,
        quantity: Decimal | int | str | None = None,
        trigger: Decimal | int | str | None = None,
    ) -> bool:
        """Amend an open order (limit price, total quantity, trigger).  The risk engine checks the
        new values first; ``False`` means it refused (the reason is logged and published).  The
        venue then confirms with ``PENDING_UPDATE`` followed by the working state again; the order
        loses its queue priority."""
        return self.host.modify_order(
            client_order_id,
            self.id,
            price=None if price is None else to_decimal(price, "price"),
            quantity=None if quantity is None else to_decimal(quantity, "quantity"),
            trigger_price=None if trigger is None else to_decimal(trigger, "trigger"),
        )

    def cancel_all(self, instrument: str | None = None) -> None:
        for order in self.cache.orders(instrument, open_only=True):
            if self.host.owner_of(order.client_order_id) == self.id:
                self.cancel(order.client_order_id)

    def subscribe(self, instrument: str, kinds: Sequence[str] | None = None) -> None:
        """Receive ``kinds`` (default all of ``trade quote book bar status``) of ``instrument``."""
        split_instrument(instrument)
        chosen = tuple(kinds) if kinds is not None else tuple(_KINDS)
        unknown = [k for k in chosen if k not in _KINDS]
        if unknown:
            raise ValueError(f"unknown data kinds {unknown}; choose from {list(_KINDS)}")
        handlers = {
            "trade": self.on_trade,
            "quote": self.on_quote,
            "book": self.on_book,
            "bar": self.on_bar,
            "status": self.on_status,
        }
        defaults = {
            "trade": Strategy.on_trade,
            "quote": Strategy.on_quote,
            "book": Strategy.on_book,
            "bar": Strategy.on_bar,
            "status": Strategy.on_status,
        }
        for kind in chosen:
            if getattr(type(self), handlers[kind].__name__) is defaults[kind]:
                continue  # not overridden: nothing to deliver
            for event_type in _KINDS[kind]:
                self.host.bus.subscribe(event_type, handlers[kind], instrument=instrument)

    def set_timer(
        self,
        name: str,
        interval_ns: int,
        *,
        start_ns: int | None = None,
        stop_ns: int | None = None,
    ) -> None:
        """Repeating timer delivered to ``on_timer`` (replaces one of the same name)."""
        self._timers.add(name)
        self.clock.set_timer(
            f"{self.id}/{name}",
            interval_ns,
            self._publish_timer,
            start_ns=start_ns,
            stop_ns=stop_ns,
        )

    def set_alarm(self, name: str, at_ns: int) -> None:
        self._timers.add(name)
        self.clock.set_alarm(f"{self.id}/{name}", at_ns, self._publish_timer)

    def cancel_timer(self, name: str) -> bool:
        return self.clock.cancel_timer(f"{self.id}/{name}")

    def log(self, message: str, level: str = "info", **data: object) -> None:
        self.host.log(level, message, self.id, {k: str(v) for k, v in data.items()})

    # -- wiring (called by the runtime) -----------------------------------------------

    def _publish_timer(self, event: TimerEvent) -> None:
        self.host.deliver_timer(event)

    def _attach(self, host: StrategyHost) -> None:
        if self._host is not None:
            raise RuntimeError(f"strategy {self.id!r} is already attached")
        self._host = host
        for instrument in self.instruments:
            self.subscribe(instrument)
        cls = type(self)
        if cls.on_order is not Strategy.on_order:
            host.bus.subscribe(OrderEvent, self._order_event)
        if cls.on_fill is not Strategy.on_fill:
            host.bus.subscribe(FillEvent, self._fill_event)
        host.bus.subscribe(TimerEvent, self._timer_event)

    def _order_event(self, event: Event) -> None:
        if self.host.owner_of(event.client_order_id) == self.id:  # type: ignore[attr-defined]
            self.on_order(event)  # type: ignore[arg-type]

    def _fill_event(self, event: Event) -> None:
        if self.host.owner_of(event.client_order_id) == self.id:  # type: ignore[attr-defined]
            self.on_fill(event)  # type: ignore[arg-type]

    def _timer_event(self, event: Event) -> None:
        prefix = f"{self.id}/"
        if event.name.startswith(prefix):  # type: ignore[attr-defined]
            self.on_timer(replace(event, name=event.name[len(prefix) :]))  # type: ignore[attr-defined,type-var]


# -- bar strategy adapter -------------------------------------------------------------


class _BarHistory:
    """The ``MarketData`` subset that ``Context`` reads, grown bar by bar (causal by
    construction: it only holds bars delivered so far)."""

    _FIELDS = ("open", "high", "low", "close", "volume")

    def __init__(self, symbols: Sequence[str], limit: int) -> None:
        self._symbols = tuple(sorted(symbols))
        self._limit = limit
        self._ts: dict[str, list[int]] = {s: [] for s in symbols}
        self._bars: dict[str, list[Bar]] = {s: [] for s in symbols}
        self._cols: dict[str, dict[str, list[Decimal]]] = {
            s: {f: [] for f in self._FIELDS} for s in symbols
        }

    @property
    def symbols(self) -> tuple[str, ...]:
        return self._symbols

    def append(self, symbol: str, ts: int, event: BarEvent) -> None:
        series = self._ts[symbol]
        if series and ts <= series[-1]:
            raise ValueError(f"bars for {symbol} must have strictly increasing timestamps")
        series.append(ts)
        cols = self._cols[symbol]
        for field in self._FIELDS:
            cols[field].append(getattr(event, field))
        bars = self._bars[symbol]
        bars.append(Bar(symbol, ts, event.open, event.high, event.low, event.close, event.volume))
        if len(series) > 2 * self._limit:
            del series[: -self._limit]
            del bars[: -self._limit]
            for column in cols.values():
                del column[: -self._limit]

    def _hi(self, symbol: str, end_ts_ns: int) -> int:
        try:
            ts = self._ts[symbol]
        except KeyError:
            raise ValueError(f"unknown symbol {symbol!r}") from None
        hi = len(ts)
        while hi and ts[hi - 1] > end_ts_ns:
            hi -= 1
        return hi

    def history(self, symbol: str, end_ts_ns: int, n: int, field: str = "close") -> list[Decimal]:
        if n < 1:
            raise ValueError("n must be positive")
        if field not in self._FIELDS:
            raise ValueError(f"unknown field {field!r}")
        hi = self._hi(symbol, end_ts_ns)
        return self._cols[symbol][field][max(0, hi - n) : hi]

    def bar(self, symbol: str, ts_ns: int) -> Bar | None:
        hi = self._hi(symbol, ts_ns)
        return self._bars[symbol][hi - 1] if hi and self._ts[symbol][hi - 1] == ts_ns else None

    def last_bar(self, symbol: str, ts_ns: int) -> Bar | None:
        hi = self._hi(symbol, ts_ns)
        return self._bars[symbol][hi - 1] if hi else None

    def rows(self, symbol: str, end_ts_ns: int, n: int | None = None) -> list[Bar]:
        hi = self._hi(symbol, end_ts_ns)
        return self._bars[symbol][0 if n is None else max(0, hi - n) : hi]


class _PortfolioView:
    """``backtest.portfolio.Portfolio`` surface (the part strategies use) over the ledger."""

    def __init__(self, accounting: Accounting, ids: Mapping[str, str]) -> None:
        self._acct = accounting
        self._ids = ids

    @property
    def equity(self) -> Decimal:
        return self._acct.equity

    @property
    def cash(self) -> Decimal:
        return self._acct.cash

    @property
    def gross_exposure(self) -> Decimal:
        return self._acct.gross_exposure

    @property
    def net_exposure(self) -> Decimal:
        return self._acct.net_exposure

    @property
    def realized_pnl(self) -> Decimal:
        return self._acct.realized_pnl

    @property
    def unrealized_pnl(self) -> Decimal:
        return self._acct.unrealized_pnl

    def position(self, symbol: str) -> BarPosition:
        snap = self._acct.position(self._ids[symbol])
        return BarPosition(symbol, snap.quantity, snap.average_price, snap.realized_pnl)

    @property
    def positions(self) -> tuple[BarPosition, ...]:
        by_id = {v: k for k, v in self._ids.items()}
        return tuple(
            sorted(
                (
                    BarPosition(by_id[p.instrument], p.quantity, p.average_price, p.realized_pnl)
                    for p in self._acct.positions()
                    if p.instrument in by_id
                ),
                key=lambda p: p.symbol,
            )
        )

    def market_value(self, symbol: str) -> Decimal:
        return self._acct.position(self._ids[symbol]).market_value


_PLAIN_TYPES = frozenset({OrderType.MARKET, OrderType.LIMIT, OrderType.AT_OPEN, OrderType.AT_CLOSE})


class BarStrategyAdapter(Strategy):
    """Run a ``vietquant.backtest.strategy.Strategy`` on ``BarEvent`` s.

    ``instruments`` are the ``VENUE:SYMBOL`` ids it trades; the bar strategy sees the plain
    symbols.  Bars sharing a timestamp are delivered to it together, once all of its
    instruments reported or the timestamp ended, as the bar engine does.  ``history_limit``
    bounds the bars kept per symbol.
    """

    def __init__(
        self,
        strategy: BarStrategy,
        *,
        strategy_id: str | None = None,
        instruments: Sequence[str],
        specs: Mapping[str, Instrument] | None = None,
        history_limit: int = 100_000,
    ) -> None:
        super().__init__(strategy_id or f"bar:{strategy.name}", instruments)
        if not self.instruments:
            raise ValueError("a bar strategy needs at least one instrument")
        self.bar_strategy = strategy
        self._ids = {split_instrument(i)[1]: i for i in self.instruments}
        if len(self._ids) != len(self.instruments):
            raise ValueError("instrument symbols must be unique across venues for bar strategies")
        self._by_id = {v: k for k, v in self._ids.items()}
        self._specs = dict(specs) if specs else {}
        self._history = _BarHistory(list(self._ids), history_limit)
        self._portfolio: _PortfolioView | None = None
        self._instrument_map: dict[str, Instrument] = {}
        self._pending_ts: int | None = None
        self._pending: set[str] = set()
        self._next_id = 1
        self._groups = 0
        self._orders: dict[int, tuple[str, Order]] = {}
        self._int_ids: dict[str, int] = {}
        self._records: dict[str, list[tuple[int, float]]] = {}
        self._started = False
        self.time_state: TimeState | None = None

    @property
    def records(self) -> dict[str, tuple[tuple[int, float], ...]]:
        """Series recorded through ``Context.record``."""
        return {k: tuple(v) for k, v in self._records.items()}

    # -- OrderSink for Context --------------------------------------------------------

    def _sink_submit(
        self,
        symbol: str,
        side: Side,
        quantity: Decimal,
        limit_price: Decimal | None,
        tif: TimeInForce,
        tag: str,
        order_type: OrderType = OrderType.MARKET,
        spec: OrderSpec | None = None,
    ) -> int:
        order_id = self._next_id
        self._next_id += 1
        if limit_price is not None and order_type in (OrderType.MARKET, OrderType.LIMIT):
            order_type = OrderType.LIMIT
        spec = spec or OrderSpec()
        order = Order(
            order_id,
            symbol,
            side,
            quantity,
            order_type,
            limit_price,
            tif,
            self.clock.now_ns,
            tag,
            spec.trigger_price,
            spec.trail,
            spec.post_only,
            spec.reduce_only,
            spec.expire_ts_ns,
            spec.contingency,
        )
        wire_type: OrderType | str = spec.venue_type or order_type
        wire_spec = spec
        link = spec.contingency
        if link is not None and isinstance(link.parent_id, int):
            parent = self._orders.get(link.parent_id)
            if parent is not None:  # the venue knows orders by client order id
                wire_spec = replace(spec, contingency=replace(link, parent_id=parent[0]))
        cid = self.submit(
            self._ids[symbol],
            side,
            quantity,
            wire_type,
            limit_price,
            tif,
            tags={"tag": tag} if tag else None,
            spec=None if wire_spec.is_default else wire_spec,
        )
        self._orders[order_id] = (cid, order)
        self._int_ids[cid] = order_id
        return order_id

    def _sink_link(self, kind: ContingencyKind, order_ids: tuple[int, ...]) -> str:
        entries = []
        for order_id in order_ids:
            entry = self._orders.get(order_id)
            if entry is None:
                raise ValueError(f"order {order_id} is not open")
            entries.append(entry)
        self._groups += 1
        group = f"G{self._groups}"
        self.host.link_orders(self.id, kind, [cid for cid, _ in entries], group)
        for order_id, (cid, order) in zip(order_ids, entries, strict=True):
            old = order.contingency
            link = Contingency(kind, group, None if old is None else old.parent_id)
            self._orders[order_id] = (cid, replace(order, contingency=link))
        return group

    def _sink_modify(
        self,
        order_id: int,
        limit_price: Decimal | None,
        quantity: Decimal | None,
        trigger_price: Decimal | None,
    ) -> bool:
        entry = self._orders.get(order_id)
        if entry is None:
            return False
        cid, order = entry
        accepted = self.host.modify_order(
            cid, self.id, price=limit_price, quantity=quantity, trigger_price=trigger_price
        )
        if accepted:
            changes: dict[str, Any] = {}
            if limit_price is not None:
                changes["limit_price"] = limit_price
            if quantity is not None:
                changes["quantity"] = quantity
            if trigger_price is not None:
                changes["trigger_price"] = trigger_price
            self._orders[order_id] = (cid, replace(order, **changes))
        return accepted

    def _sink_cancel(self, order_id: int) -> bool:
        entry = self._orders.get(order_id)
        if entry is None:
            return False
        self.cancel(entry[0])
        return True

    def _sink_open_orders(self, symbol: str | None) -> tuple[Order, ...]:
        return tuple(o for _, o in self._orders.values() if symbol is None or o.symbol == symbol)

    def _sink_working(self, symbol: str) -> Decimal:
        """Signed remaining quantity of this strategy's plain resting entry orders in ``symbol``
        (market, limit and auction orders that are neither reduce-only nor contingent); the
        bar engine's ``working_quantity``."""
        oms = getattr(self.host, "oms", None)
        total = Decimal(0)
        for cid, order in self._orders.values():
            if (
                order.symbol != symbol
                or order.type not in _PLAIN_TYPES
                or order.reduce_only
                or order.contingency is not None
                or order.tag in ("margin_call", "roll")
            ):
                continue
            managed = None if oms is None else oms.find(cid)
            remaining = order.quantity if managed is None else managed.remaining
            total += order.side.sign * remaining
        return total

    def _sink_record(self, ts_ns: int, values: Mapping[str, float]) -> None:
        for name, value in values.items():
            self._records.setdefault(name, []).append((ts_ns, value))

    def _context(self, ts: int) -> Context:
        assert self._portfolio is not None
        return Context(ts, self._history, self._instrument_map, self._portfolio, _Sink(self))  # type: ignore[arg-type]

    # -- lifecycle --------------------------------------------------------------------

    def on_start(self) -> None:
        self._portfolio = _PortfolioView(self.portfolio, self._ids)
        for symbol, instrument in self._ids.items():
            spec = self._specs.get(symbol)
            if spec is None:
                rules = self.rules(instrument)
                venue, _ = split_instrument(instrument)
                spec = Instrument(
                    symbol=symbol,
                    currency=rules.currency,
                    tick_size=min(t for _, t in rules.ticks.steps),
                    lot_size=rules.lot_size,
                    multiplier=rules.multiplier,
                    venue=venue,
                )
            self._instrument_map[symbol] = spec
        ctx = self._context(self.clock.now_ns)
        self.time_state = self.bar_strategy._vq_start(ctx)
        self.bar_strategy.on_start(ctx)
        self._started = True

    def on_bar(self, event: BarEvent) -> None:
        symbol = self._by_id.get(event.instrument)
        if symbol is None:
            return
        ts = event.ts_init
        if self._pending_ts is not None and ts != self._pending_ts:
            self._flush()
        self._history.append(symbol, ts, event)
        self._pending_ts = ts
        self._pending.add(symbol)
        if len(self._pending) == len(self._ids):
            self._flush()

    def on_instant(self, ts_ns: int) -> None:
        if self._pending_ts is not None:
            self._flush()

    def _flush(self) -> None:
        ts = self._pending_ts
        assert ts is not None
        self._pending_ts = None
        self._pending.clear()
        if self.portfolio.equity <= 0:
            return  # ruined: the bar engine stops here too
        ctx = self._context(ts)
        assert self.time_state is not None
        self.time_state.before_bar(ctx)
        self.bar_strategy.on_bar(ctx)

    def on_order(self, event: OrderEvent) -> None:
        order_id = self._int_ids.get(event.client_order_id)
        if order_id is None:
            return
        if event.state.is_terminal:
            self._orders.pop(order_id, None)
            return
        entry = self._orders.get(order_id)
        if entry is not None and event.quantity != entry[1].quantity:  # sized by a parent / OUO
            self._orders[order_id] = (entry[0], replace(entry[1], quantity=event.quantity))

    def on_fill(self, event: FillEvent) -> None:
        order_id = self._int_ids.get(event.client_order_id)
        if order_id is None:
            return
        liquidity = Liquidity.MAKER if event.liquidity == "maker" else Liquidity.TAKER
        fill = Fill(
            order_id,
            self._by_id[event.instrument],
            event.side,
            event.quantity,
            event.price,
            event.ts_init,
            event.fee,
            liquidity,
        )
        ctx = self._context(event.ts_init)
        if self.time_state is not None:
            self.time_state.on_fill(ctx, fill)
        self.bar_strategy.on_fill(ctx, fill)

    def on_stop(self) -> None:
        if self._pending_ts is not None:
            self._flush()
        if self._started:
            self.bar_strategy.on_end(self._context(self.clock.now_ns))


class _Sink:
    """``OrderSink`` bound to one adapter (a thin forwarder, so ``Context`` stays unchanged)."""

    __slots__ = ("_a",)

    def __init__(self, adapter: BarStrategyAdapter) -> None:
        self._a = adapter

    @property
    def time_state(self) -> TimeState | None:
        return self._a.time_state

    def priced(self, symbol: str) -> Instrument:
        rules = self._a.rules(self._a._ids[symbol])
        return on_ladder(self._a._instrument_map[symbol], rules.ticks, rules.lot_size)

    def submit(
        self,
        symbol: str,
        side: Side,
        quantity: Decimal,
        limit_price: Decimal | None,
        tif: TimeInForce,
        tag: str,
        order_type: OrderType = OrderType.MARKET,
        spec: OrderSpec | None = None,
    ) -> int:
        return self._a._sink_submit(symbol, side, quantity, limit_price, tif, tag, order_type, spec)

    @property
    def hedging(self) -> bool:
        """Whether the simulated venue keeps long and short legs (``oms="hedging"``)."""
        return getattr(getattr(self._a.host, "venue", None), "oms", "netting") == "hedging"

    def legs(self, symbol: str) -> tuple[Decimal, Decimal]:
        """``(long, short)`` of ``symbol``: the venue's legs, else the net position split."""
        host = self._a.host
        instrument = self._a._ids[symbol]
        legs = getattr(getattr(host, "venue", None), "legs", None)
        if legs is not None:
            return legs(instrument)
        held = host.accounting.quantity(instrument)
        return max(held, Decimal(0)), max(-held, Decimal(0))

    def cancel(self, order_id: int) -> bool:
        return self._a._sink_cancel(order_id)

    def open_orders(self, symbol: str | None) -> tuple[Order, ...]:
        return self._a._sink_open_orders(symbol)

    def working_quantity(self, symbol: str) -> Decimal:
        return self._a._sink_working(symbol)

    def link(self, kind: ContingencyKind, order_ids: tuple[int, ...]) -> str:
        return self._a._sink_link(kind, order_ids)

    def modify(
        self,
        order_id: int,
        *,
        limit_price: Decimal | None = None,
        quantity: Decimal | None = None,
        trigger_price: Decimal | None = None,
    ) -> bool:
        return self._a._sink_modify(order_id, limit_price, quantity, trigger_price)

    def record(self, ts_ns: int, values: Mapping[str, float]) -> None:
        self._a._sink_record(ts_ns, values)


# -- example strategies ---------------------------------------------------------------


class MarketMaker(Strategy):
    """Quote a bid and an ask around the mid, skewed against inventory.

    Every ``refresh_s`` seconds it cancels its quotes and posts new limit orders at
    ``fair * (1 -/+ half_spread_bps / 10000)`` snapped to the venue's tick ladder (bid down,
    ask up, so quotes are never more aggressive than intended), where ``fair`` is the mid
    shifted by ``skew_bps_per_unit`` bps per unit of position.  Size is ``quote_size`` rounded
    down to lots.  It stops bidding at ``max_position`` and, where the market forbids
    shorting, never offers more than it holds.  Needs a quote, book or trade price.
    """

    name = "market_maker"

    def __init__(
        self,
        strategy_id: str | None = None,
        instruments: Sequence[str] = (),
        *,
        instrument: str | None = None,
        half_spread_bps: Decimal | int | str = 10,
        quote_size: Decimal | int | str = 1,
        max_position: Decimal | int | str = 10,
        skew_bps_per_unit: Decimal | int | str = 0,
        refresh_s: float = 1.0,
    ) -> None:
        instrument = instrument or (instruments[0] if instruments else None)
        if instrument is None:
            raise ValueError("market_maker needs an instrument")
        super().__init__(strategy_id, tuple(dict.fromkeys([instrument, *instruments])))
        self.instrument = instrument
        self.half_spread_bps = to_decimal(half_spread_bps, "half_spread_bps")
        self.quote_size = to_decimal(quote_size, "quote_size")
        self.max_position = to_decimal(max_position, "max_position")
        self.skew_bps_per_unit = to_decimal(skew_bps_per_unit, "skew_bps_per_unit")
        if not self.half_spread_bps > 0 or not self.quote_size > 0 or not self.max_position > 0:
            raise ValueError("half_spread_bps, quote_size and max_position must be positive")
        if not (isinstance(refresh_s, int | float) and math.isfinite(refresh_s) and refresh_s > 0):
            raise ValueError("refresh_s must be positive")
        self._refresh_ns = max(1, int(refresh_s * 1_000_000_000))
        self._live: dict[Side, str] = {}
        self.quotes_sent = 0

    def on_start(self) -> None:
        self.set_timer("requote", self._refresh_ns)

    def on_timer(self, event: TimerEvent) -> None:
        if event.name == "requote":
            self._requote()

    def on_order(self, event: OrderEvent) -> None:
        if event.state.is_terminal and self._live.get(event.side) == event.client_order_id:
            del self._live[event.side]

    def _requote(self) -> None:
        mid = self.cache.mid(self.instrument) or self.cache.price(self.instrument)
        if mid is None:
            return
        for cid in list(self._live.values()):
            self.cancel(cid)
        rules = self.rules(self.instrument)
        position = self.portfolio.quantity(self.instrument)
        fair = mid * (1 - self.skew_bps_per_unit * position / 10_000)
        spread = self.half_spread_bps / 10_000
        bid = rules.ticks.round(fair * (1 - spread), Side.BUY)
        ask = rules.ticks.round(fair * (1 + spread), Side.SELL)
        if ask <= bid:
            ask = bid + rules.ticks.tick(bid)
        lot = rules.lot_size
        size = (self.quote_size // lot) * lot
        if size <= 0:
            self.log("quote_size is below one lot", "warning")
            return
        if position + size <= self.max_position:
            self._quote(Side.BUY, size, bid)
        sell = size
        if not rules.allow_short:
            sell = (min(size, self.portfolio.settled_quantity(self.instrument)) // lot) * lot
        if sell > 0 and position - sell >= -self.max_position:
            self._quote(Side.SELL, sell, ask)

    def _quote(self, side: Side, size: Decimal, price: Decimal) -> None:
        self._live[side] = self.submit(self.instrument, side, size, "limit", price, "gtc")
        self.quotes_sent += 1


class TwapExecutor(Strategy):
    """Work a parent order evenly over ``duration_s`` seconds in ``slices`` child orders.

    The first slice goes out at start, then one per interval.  Slices are ``quantity / slices``
    rounded down to lots; the last carries the remainder, in whole lots (below one lot as an odd
    lot where the venue takes one).  ``order_type="market"`` sends market orders; ``"limit"``
    sends limits at the touch (ask for buys, bid for sells) moved ``limit_offset_bps`` through
    it, and carries an unsent slice forward when there is no price.  At a broker a slice due in a
    break, an auction or outside the session waits for the next continuous trading of the market
    (a simulated or paper venue keeps it), but not for another day once ``duration_s`` is over:
    the rest is then left unsent.  A market slice on a venue without market orders goes as a
    limit at the far end of today's price band, the ceiling to buy, the floor to sell.

    What is carried forward and what a refused slice did not fill is spread over the slices still
    due, each at most twice ``quantity / slices`` (or one lot), so that a long refusal does not
    end in one large order; a slice that was cancelled or expired is not sent again.  A slice
    carries at most what one order may
    (:meth:`~vietquant.runtime.risk.RiskEngine.order_cap`); the first one cut is logged, and so
    is what is left unsent.  ``done`` is true when no slice is due any more; ``filled`` counts
    executions.
    """

    name = "twap_executor"

    def __init__(
        self,
        strategy_id: str | None = None,
        instruments: Sequence[str] = (),
        *,
        instrument: str | None = None,
        side: str = "buy",
        quantity: Decimal | int | str = 1,
        duration_s: float = 60.0,
        slices: int = 10,
        order_type: str = "market",
        limit_offset_bps: Decimal | int | str = 0,
        tif: str = "day",
    ) -> None:
        instrument = instrument or (instruments[0] if instruments else None)
        if instrument is None:
            raise ValueError("twap_executor needs an instrument")
        super().__init__(strategy_id, tuple(dict.fromkeys([instrument, *instruments])))
        self.instrument = instrument
        self.side = _side(side)
        self.quantity = to_decimal(quantity, "quantity")
        if not self.quantity > 0:
            raise ValueError("quantity must be positive")
        if isinstance(slices, bool) or not isinstance(slices, int) or slices < 1:
            raise ValueError("slices must be a positive integer")
        if not (
            isinstance(duration_s, int | float) and math.isfinite(duration_s) and duration_s > 0
        ):
            raise ValueError("duration_s must be positive")
        if order_type not in _BASE_TYPES:
            raise ValueError("order_type must be 'market' or 'limit'")
        self.slices = slices
        self.order_type = order_type
        self.tif = tif
        self.limit_offset_bps = to_decimal(limit_offset_bps, "limit_offset_bps")
        self._duration_ns = int(duration_s * 1_000_000_000)
        self._until_ns = 0  # when the asked duration is over
        self._interval_ns = max(1, self._duration_ns // slices)
        self._orders: list[ManagedOrder] = []
        self._cut = False  # a slice above what one order may carry was logged
        self.filled = _ZERO
        self.slices_done = 0
        self.done = False

    @property
    def sent(self) -> Decimal:
        """What the slices carry: a refused one counts only for what it filled."""
        return sum(
            (
                max(o.filled, o.reported_filled) if o.state is OrderState.REJECTED else o.quantity
                for o in self._orders
            ),
            _ZERO,
        )

    def on_start(self) -> None:
        self._until_ns = self.clock.now_ns + self._duration_ns
        self.set_timer("slice", self._interval_ns, start_ns=self.clock.now_ns)

    def on_fill(self, event: FillEvent) -> None:
        self.filled += event.quantity

    def on_timer(self, event: TimerEvent) -> None:
        if event.name != "slice" or self.done:
            return
        risk = self.host.risk  # type: ignore[attr-defined]
        rules = self.rules(self.instrument)
        # a slice is marketable (a market order, or a limit at the touch): continuous trading only
        opens_ns = risk.opens_at(self.instrument, "MTL")
        if opens_ns is not None:
            if opens_ns > self._until_ns and self._day(opens_ns) != self._day(self.clock.now_ns):
                self._end()
            return
        left = self.quantity - self.sent
        slices_left = self.slices - self.slices_done
        lot = rules.lot_size
        if slices_left == 1:
            piece = board_quantity(left, Decimal(1), lot, rules.odd_lot_allowed)
        else:
            piece = (left / slices_left // lot) * lot
        piece = min(piece, max(lot, (2 * self.quantity / self.slices // lot) * lot))
        price = None
        kind = self.order_type
        if kind == "market" and piece > 0 and not risk.venue_market_orders(self.instrument):
            kind, price = "limit", risk.band_edge(self.instrument, self.side)
            if price is None:
                self.log("no price band for a market slice; carrying it forward", "warning")
                piece = _ZERO
        elif kind == "limit" and piece > 0:
            price = self._limit_price(rules)
            if price is None:
                self.log("no price for a limit slice; carrying it forward", "warning")
                piece = _ZERO
        if piece > 0:
            cap = risk.order_cap(self.instrument, price)
            most = piece if cap is None else (cap // lot) * lot
            if 0 < most < piece:  # below one lot the refusal names the cap
                if not self._cut:
                    self._cut = True
                    self.log(
                        f"a slice of {piece} is cut to {most}, all one order carries", "warning"
                    )
                piece = most
            cid = self.submit(self.instrument, self.side, piece, kind, price, self.tif)
            self._orders.append(self.host.oms.get(cid))  # type: ignore[attr-defined]
        self.slices_done += 1
        if self.slices_done >= self.slices or self.sent >= self.quantity:
            self._end()

    def _day(self, ts_ns: int) -> date:
        """The date at the venue."""
        return from_ns(ts_ns).astimezone(self.rules(self.instrument).calendar.tz).date()

    def _end(self) -> None:
        self.done = True
        self.cancel_timer("slice")
        if self.sent < self.quantity:
            self.log(f"unsent remainder {self.quantity - self.sent}", "warning")

    def _limit_price(self, rules: MarketRules) -> Decimal | None:
        quote = self.cache.quote(self.instrument)
        buy = self.side is Side.BUY
        touch = None
        if quote is not None:
            touch = quote.ask if buy else quote.bid
        touch = touch or self.cache.price(self.instrument)
        if touch is None:
            return None
        shift = touch * self.limit_offset_bps / 10_000
        raw = touch + shift if buy else touch - shift
        return rules.ticks.round(raw, Side.SELL if buy else Side.BUY)


# -- registry --------------------------------------------------------------------------


def _builtin_strategies() -> dict[str, Any]:
    return {
        MarketMaker.name: MarketMaker,
        TwapExecutor.name: TwapExecutor,
        "cross_venue_maker": lazy("vietquant.runtime.cross_venue:CrossVenueMaker"),
        "algo_executor": lazy("vietquant.runtime.executors:AlgoExecutor"),
        "webhook": lazy("vietquant.runtime.webhook:WebhookStrategy"),
        "rl_policy": lazy("vietquant.rl.runtime_env:PolicyStrategy"),
    }


def _is_strategy(value: object) -> bool:
    return isinstance(value, type) and issubclass(value, Strategy)


strategies: Registry[type[Strategy]] = Registry(
    "runtime strategy",
    "vietquant.runtime_strategies",
    _is_strategy,
    "a vietquant.runtime.strategy.Strategy subclass built as "
    "cls(strategy_id=..., instruments=..., **params)",
    _builtin_strategies,
    slot="runtime_strategies",
    usage='node config: "strategies": [{"name": N, "params": {...}, "instruments": [...]}]; '
    "make_strategy(N, params)",
)


class _StrategyTable(MutableMapping[str, type[Strategy]]):
    """:data:`strategies` as a mapping, for code that used the former ``STRATEGIES`` dict:
    reading a name resolves it, assigning registers it and deleting removes a registration."""

    def __getitem__(self, name: str) -> type[Strategy]:
        try:
            return strategies.get(name)
        except PluginError:
            raise KeyError(name) from None

    def __setitem__(self, name: str, cls: type[Strategy]) -> None:
        register_strategy(name, cls)

    def __delitem__(self, name: str) -> None:
        try:
            strategies.unregister(name)
        except PluginError:
            raise KeyError(name) from None

    def __iter__(self) -> Iterator[str]:
        return iter(strategies.names())

    def __len__(self) -> int:
        return len(strategies.names())

    def __contains__(self, name: object) -> bool:
        return name in strategies


STRATEGIES: MutableMapping[str, type[Strategy]] = _StrategyTable()


def register_strategy(name: str, cls: type[Strategy]) -> None:
    """Make a runtime strategy class available to configs as ``name``."""
    if not _is_strategy(cls):
        raise ValueError("cls must be a runtime Strategy subclass")
    if not isinstance(name, str) or name in strategies.known() or name.startswith("bar:"):
        raise ValueError(f"strategy name {name!r} is already taken")
    strategies.register(name, cls)


def make_strategy(
    name: str,
    params: Mapping[str, Any] | None = None,
    *,
    strategy_id: str | None = None,
    instruments: Sequence[str] = (),
) -> Strategy:
    """Build a runtime strategy: a name of :data:`strategies` (``"market_maker"``,
    ``"twap_executor"``, ``"algo_executor"``, ``"webhook"``, ``"rl_policy"``, a registered or
    installed one), or ``"bar:<name>"`` for any bar strategy known to
    ``vietquant.backtest.strategy`` / plugins."""
    params = dict(params or {})
    if name.startswith("bar:"):
        from vietquant.backtest.strategy import build_strategy

        return BarStrategyAdapter(
            build_strategy(name[4:], params), strategy_id=strategy_id, instruments=instruments
        )
    if name not in strategies.known():
        raise ValueError(
            f"unknown strategy {name!r}; choose from {strategies.names()} or 'bar:<name>'"
        )
    cls = strategies.get(name)
    try:
        return cls(strategy_id=strategy_id, instruments=instruments, **params)
    except TypeError as exc:
        raise ValueError(f"invalid parameters for {name}: {exc}") from None


__all__ = [
    "BarStrategyAdapter",
    "MarketMaker",
    "STRATEGIES",
    "Strategy",
    "StrategyHost",
    "TwapExecutor",
    "make_strategy",
    "register_strategy",
    "strategies",
    "to_decimal",
]
