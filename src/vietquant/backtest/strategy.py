"""Strategy API and reference strategies.

A :class:`Context` is the only window a strategy has on the world.  It is built by
the engine for one timestamp and exposes bars with ``ts_ns <= ctx.ts_ns`` only, so
point-in-time correctness holds by construction.  Orders submitted through it
execute no earlier than the next bar.

Target helpers size from the *current position* and the last close; pending orders
are not netted.  Built-in strategies therefore trade on a schedule or on signal
changes rather than on every bar.
"""

from __future__ import annotations

import functools
import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import datetime
from decimal import Context as DecimalContext
from decimal import Decimal, Inexact, getcontext
from typing import TYPE_CHECKING, ClassVar, NamedTuple, Protocol

from vietquant.backtest.orders import TOUCH_TYPES, BasketLink, OrderSpec, stop_level
from vietquant.backtest.portfolio import Portfolio, Position
from vietquant.backtest.timeframes import (
    DataView,
    Informative,
    TimeState,
    WarmupSpec,
    canonical_timeframe,
    check_warmup,
    make_schedule,
    make_time_bars,
)
from vietquant.core.domain import (
    Bar,
    Contingency,
    ContingencyKind,
    Fill,
    Instrument,
    Order,
    OrderType,
    Side,
    TimeInForce,
    Trail,
    TrailKind,
    from_ns,
    to_ns,
)
from vietquant.core.schedule import DateRule, TimeRule
from vietquant.data.bars import FIELDS, MarketData

if TYPE_CHECKING:
    from datetime import date

    from vietquant.data.consolidate import Consolidator
    from vietquant.data.universe import Universe


class OrderSink(Protocol):
    """Order channel implemented by the engine."""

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
    ) -> int: ...

    def cancel(self, order_id: int) -> bool: ...

    def link(self, kind: ContingencyKind, order_ids: tuple[int, ...]) -> str: ...

    def modify(
        self,
        order_id: int,
        *,
        limit_price: Decimal | None = None,
        quantity: Decimal | None = None,
        trigger_price: Decimal | None = None,
    ) -> bool: ...

    def open_orders(self, symbol: str | None) -> tuple[Order, ...]: ...

    def record(self, ts_ns: int, values: Mapping[str, float]) -> None: ...


_ORDER_TYPE_NAMES = {
    "market": OrderType.MARKET,
    "limit": OrderType.LIMIT,
    "at_open": OrderType.AT_OPEN,
    "ato": OrderType.AT_OPEN,
    "moo": OrderType.AT_OPEN,
    "at_close": OrderType.AT_CLOSE,
    "atc": OrderType.AT_CLOSE,
    "moc": OrderType.AT_CLOSE,
    "stop": OrderType.STOP,
    "stop_limit": OrderType.STOP_LIMIT,
    "mit": OrderType.MIT,
    "lit": OrderType.LIT,
    "trailing_stop": OrderType.TRAILING_STOP,
    "trailing_stop_limit": OrderType.TRAILING_STOP_LIMIT,
    "mtl": OrderType.MTL,
    "plo": OrderType.PLO,
    "negotiated": OrderType.NEGOTIATED,
}
# Venue types that are a market (or limit) order with fill-or-kill / immediate-or-cancel
# semantics; a ruled symbol must list them in ``MarketRules.order_types``.
_VENUE_TYPES = {"mok": ("MOK", TimeInForce.FOK), "mak": ("MAK", TimeInForce.IOC)}


def _order_type(value: OrderType | str) -> OrderType:
    if isinstance(value, OrderType):
        return value
    try:
        return _ORDER_TYPE_NAMES[str(value).lower()]
    except KeyError:
        raise ValueError(
            f"unknown order type {value!r}; use one of "
            f"{sorted(_ORDER_TYPE_NAMES) + sorted(_VENUE_TYPES)}"
        ) from None


def _tif(value: TimeInForce | str) -> TimeInForce:
    if isinstance(value, TimeInForce):
        return value
    try:
        return TimeInForce(str(value).lower())
    except ValueError:
        raise ValueError(f"unknown time in force {value!r}") from None


def _decimal(value: object, name: str) -> Decimal:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        out = value if isinstance(value, Decimal) else Decimal(str(value))
    except Exception:
        raise ValueError(f"{name} must be a number, got {value!r}") from None
    if not out.is_finite():
        raise ValueError(f"{name} must be finite")
    return out


def _trail(
    value: Trail | Decimal | int | float | str,
    activation: Decimal | None = None,
    limit_offset: Decimal | None = None,
) -> Trail:
    """A :class:`Trail` from ``Trail``, a price offset or text such as ``"2%"``, ``"50bps"``,
    ``"3 ticks"``."""
    if isinstance(value, Trail):
        if activation is None and limit_offset is None:
            return value
        return Trail(
            value.kind,
            value.offset,
            value.activation if activation is None else activation,
            value.limit_offset if limit_offset is None else limit_offset,
        )
    kind, text = TrailKind.PRICE, str(value).strip().lower()
    for suffix, k, scale in (
        ("%", TrailKind.BPS, Decimal(100)),
        ("bps", TrailKind.BPS, Decimal(1)),
        ("ticks", TrailKind.TICKS, Decimal(1)),
        ("tick", TrailKind.TICKS, Decimal(1)),
        ("t", TrailKind.TICKS, Decimal(1)),
    ):
        if text.endswith(suffix):
            kind, text, factor = k, text[: -len(suffix)].strip(), scale
            break
    else:
        factor = Decimal(1)
    offset = _decimal(text if isinstance(value, str) else value, "trail") * factor
    return Trail(kind, offset, activation, limit_offset or Decimal(0))


def _expire(value: int | datetime | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            raise ValueError("expire must be an aware datetime or integer nanoseconds")
        return to_ns(value)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("expire must be an aware datetime or integer nanoseconds")
    return value


class Bracket(NamedTuple):
    """Ids returned by :meth:`Context.bracket`; absent legs are ``None`` (``entry`` is 0 if the
    quantity rounded to nothing and no order was placed)."""

    entry: int
    stop: int | None = None
    target: int | None = None
    trail: int | None = None
    time_stop: int | None = None

    @property
    def ids(self) -> tuple[int, ...]:
        return tuple(i for i in self if i)


class Leg(NamedTuple):
    """One leg of :meth:`Context.basket`: a signed quantity (``> 0`` buys) of ``symbol``, at
    ``limit`` or at the market."""

    symbol: str
    quantity: Decimal
    limit: Decimal | None = None


class Basket(NamedTuple):
    """What :meth:`Context.basket` returns: the group id and the leg order ids (empty if a
    wrapper refused a leg, in which case the legs already placed were cancelled)."""

    group: str
    ids: tuple[int, ...]


class Context:
    """Point-in-time view for one timestamp plus order entry."""

    __slots__ = ("_baskets", "_data", "_owner", "_sink", "instruments", "portfolio", "ts_ns")

    def __init__(
        self,
        ts_ns: int,
        data: MarketData,
        instruments: Mapping[str, Instrument],
        portfolio: Portfolio,
        sink: OrderSink,
    ) -> None:
        self.ts_ns = ts_ns
        self.instruments = instruments
        self.portfolio = portfolio
        self._data = data
        self._sink = sink
        self._owner: object = None
        self._baskets = 0

    @property
    def symbols(self) -> tuple[str, ...]:
        return self._data.symbols

    @property
    def data(self) -> DataView:
        """Read-only market data up to now (nothing later is reachable through it)."""
        return DataView(self._data, self.ts_ns)

    @property
    def sink(self) -> OrderSink:
        """The order channel behind this context; wrappers build a guarded context with
        :meth:`with_sink`."""
        return self._sink

    def with_sink(self, sink: OrderSink, owner: object = None) -> Context:
        """A context at the same instant over the same data and portfolio but another order
        channel (how protections and audits wrap a strategy).  ``owner`` is the wrapped strategy
        the new context is handed to, so schedules and consolidators it registers run through
        the same wrapper."""
        out = Context(self.ts_ns, self._data, self.instruments, self.portfolio, sink)
        out._owner = self._owner if owner is None else owner
        return out

    def priced(self, symbol: str) -> Instrument:
        """The instrument on the tick ladder of the venue rules in force: ``round_price``,
        ``tick_at`` and ``shift_price`` then use the step at the price (HOSE: 10, 50 or 100 VND)
        instead of the flat ``tick_size``.  Without rules it is the plain instrument."""
        instrument = self._instrument(symbol)
        look = getattr(self._sink, "priced", None)
        return instrument if look is None else look(symbol)

    @property
    def now(self) -> datetime:
        """The current bar's close time as an aware UTC datetime."""
        return from_ns(self.ts_ns)

    def _time(self) -> TimeState | None:
        return getattr(self._sink, "time_state", None)

    @property
    def warming_up(self) -> bool:
        """Whether the strategy is inside its warm-up (see ``Strategy.set_warmup``); orders are
        refused meanwhile."""
        state = self._time()
        return state is not None and state.warming(self._owner)

    @property
    def timeframes(self) -> tuple[str, ...]:
        """Higher timeframes declared with ``Strategy.informative``."""
        state = self._time()
        return () if state is None else tuple(state.frames)

    def _frame(self, timeframe: str, symbol: str):
        state = self._time()
        if state is None:
            raise RuntimeError("this run has no time state: timeframes need the bar engine")
        self._instrument(symbol)
        return state.frame(timeframe).get(symbol)

    def history(
        self, symbol: str, n: int, field: str = "close", *, timeframe: str | None = None
    ) -> list[Decimal]:
        """Up to ``n`` latest ``field`` values, the current bar included.

        With ``timeframe`` (declared via ``Strategy.informative``) the values come from the
        latest *completed* bars of that timeframe: the bar still forming is excluded."""
        if timeframe is None:
            return self._data.history(symbol, self.ts_ns, n, field)
        if n < 1:
            raise ValueError("n must be positive")
        if field not in FIELDS:
            raise ValueError(f"unknown field {field!r}")
        column = self._frame(timeframe, symbol).cols[field]
        return column[max(0, len(column) - n) :]

    def bar(
        self, symbol: str, timeframe: str | None = None, *, partial: bool = False
    ) -> Bar | None:
        """The latest bar at or before now, or ``None``.

        With ``timeframe`` it is the latest completed bar of that timeframe (stamped at its
        close edge).  ``partial=True`` returns the bar still forming instead, built from the
        base bars up to now and stamped at its nominal close."""
        if timeframe is None:
            if partial:
                raise ValueError("partial bars need a timeframe")
            return self._data.last_bar(symbol, self.ts_ns)
        frame = self._frame(timeframe, symbol)
        if partial:
            return frame.tb.peek()
        return frame.bars[-1] if frame.bars else None

    def bars(self, symbol: str, n: int, timeframe: str | None = None) -> list[Bar]:
        """Up to ``n`` latest bars (completed ones for a ``timeframe``), oldest first."""
        if n < 1:
            raise ValueError("n must be positive")
        if timeframe is not None:
            found = self._frame(timeframe, symbol).bars
            return found[max(0, len(found) - n) :]
        return self.data.bars(symbol, n)

    def consolidate(
        self,
        symbol: str,
        consolidator: Consolidator,
        handler: Callable[[Context, Bar], object],
    ) -> None:
        """Feed ``symbol``'s bars to ``consolidator`` from the next step on; ``handler(ctx, bar)``
        runs before ``on_bar`` at the step a consolidated bar completes.  The consolidator is
        reset at the start of each run.  Register in ``on_start``."""
        state = self._time()
        if state is None:
            raise RuntimeError("this run has no time state: consolidators need the bar engine")
        self._instrument(symbol)
        state.add_consolidator(state.owner_of(self._owner), symbol, consolidator, handler)

    def view(
        self, symbol: str, field: str = "close", n: int | None = None
    ) -> tuple[list[Decimal], int]:
        """``(column, hi)`` without copying: ``column[:hi]`` are the values up to now, the current
        bar included.  The list is shared with the data and must not be modified.  Use it for
        running statistics that update in O(1) per bar instead of re-slicing :meth:`history`.

        ``n`` is the number of trailing values the caller will read.  Backtest data returns the
        same full column on every call, so indices stay valid from bar to bar; a data source that
        keeps only a sliding window (the live runtime) returns a fresh list of the last ``n``
        values instead, so callers must not assume that the list object or its length persists."""
        view = getattr(self._data, "view", None)
        if view is not None:
            return view(symbol, self.ts_ns, field)
        column = self._data.history(symbol, self.ts_ns, 1 << 31 if n is None else n, field)
        return column, len(column)

    def position(self, symbol: str) -> Position:
        """The current position of ``symbol`` (quantity, average price, realised P&L)."""
        self._instrument(symbol)
        return self.portfolio.position(symbol)

    def is_long(self, symbol: str) -> bool:
        return self.position(symbol).quantity > 0

    def is_short(self, symbol: str) -> bool:
        return self.position(symbol).quantity < 0

    def is_flat(self, symbol: str) -> bool:
        return self.position(symbol).quantity == 0

    def legs(self, symbol: str) -> tuple[Decimal, Decimal]:
        """``(long, short)`` sizes of ``symbol``: the separate legs under ``oms="hedging"``, else
        the net position split by sign."""
        self._instrument(symbol)
        legs = getattr(self._sink, "legs", None)
        if legs is None:
            held = self._held(symbol)
            return max(held, Decimal(0)), max(-held, Decimal(0))
        return legs(symbol)

    def price(self, symbol: str) -> Decimal | None:
        """Last close at or before now, or ``None`` if the symbol has no bar yet."""
        bar = self._data.last_bar(symbol, self.ts_ns)
        return bar.close if bar else None

    def order(
        self,
        symbol: str,
        quantity: Decimal,
        *,
        limit: Decimal | None = None,
        tif: TimeInForce | str = TimeInForce.GTC,
        tag: str = "",
        type: OrderType | str | None = None,
        trigger: Decimal | None = None,
        trail: Trail | Decimal | int | str | None = None,
        expire: int | datetime | None = None,
        post_only: bool = False,
        reduce_only: bool = False,
    ) -> int:
        """Submit a signed order (``quantity > 0`` buys).  Returns the order id, or 0 if the
        quantity rounds to zero lots and nothing was submitted.

        ``type`` selects ``"market"``/``"limit"`` (inferred from ``limit`` when omitted), an
        auction order (``"ATO"``/``"MOO"``/``"at_open"`` fills at the open of the first eligible
        bar of a session, ``"ATC"``/``"MOC"``/``"at_close"`` at the close of the last one; no
        ``limit``), or a conditional / venue type: ``"stop"`` and ``"mit"`` need ``trigger``,
        ``"stop_limit"`` and ``"lit"`` ``trigger`` and ``limit``, ``"trailing_stop"`` /
        ``"trailing_stop_limit"`` a ``trail`` (a :class:`~vietquant.core.domain.Trail`, a price
        offset, or text like ``"2%"``, ``"50bps"``, ``"3 ticks"``), ``"mtl"`` is market-to-limit
        and ``"mok"`` / ``"mak"`` are market orders with fill-or-kill / immediate-or-cancel
        semantics (a ruled symbol must list them).  Without ``type`` it is inferred from
        ``limit`` / ``trigger`` / ``trail``.  ``tif="gtd"`` needs ``expire`` (an aware datetime
        or UTC nanoseconds; giving ``expire`` alone implies GTD).  ``post_only`` refuses a limit
        order that would take liquidity; ``reduce_only`` never lets it grow or flip a position
        (under ``oms="hedging"`` it closes the matching leg).  ``"plo"`` is the HNX post-close
        order (priceless, fills at the closing price) and ``"negotiated"`` a put-through order at
        the agreed ``limit`` price, which is not rounded to the board's tick; both need the
        matching board in ``BacktestConfig.boards``."""
        if self.warming_up:
            raise RuntimeError("orders are blocked while the strategy is warming up")
        instrument = self._instrument(symbol)
        tif = _tif(tif)
        venue_type = None
        if isinstance(type, str) and type.lower() in _VENUE_TYPES:
            venue_type, forced = _VENUE_TYPES[type.lower()]
            if tif not in (TimeInForce.GTC, forced):
                raise ValueError(f"{venue_type} orders are {forced.value} orders; tif conflicts")
            tif, kind = forced, None
        else:
            kind = None if type is None else _order_type(type)
        if kind in (OrderType.AT_OPEN, OrderType.AT_CLOSE, OrderType.PLO) and limit is not None:
            raise ValueError(f"{kind.value} orders must not carry a limit price")
        if kind is OrderType.LIMIT and limit is None:
            raise ValueError("limit orders require a limit price")
        if kind is OrderType.MARKET and limit is not None:
            raise ValueError("market orders must not carry a limit price")
        if kind is OrderType.NEGOTIATED and limit is None:
            raise ValueError("negotiated orders require a limit price")
        expire_ns = _expire(expire)
        if expire_ns is not None and tif is TimeInForce.GTC:
            tif = TimeInForce.GTD
        if tif is TimeInForce.GTD and expire_ns is None:
            raise ValueError("tif 'gtd' needs expire")
        trail_spec = None if trail is None else _trail(trail)
        rounded = instrument.round_quantity(_decimal(quantity, "quantity"))
        if rounded == 0:
            return 0
        side = Side.BUY if rounded > 0 else Side.SELL
        price = (
            None
            if limit is None
            else limit
            if kind is OrderType.NEGOTIATED
            else instrument.round_price(limit, side)
        )
        trig = None if trigger is None else self._trigger(symbol, side, trigger, kind)
        if kind is None:
            if trail_spec is not None:
                kind = (
                    OrderType.TRAILING_STOP_LIMIT
                    if trail_spec.limit_offset
                    else OrderType.TRAILING_STOP
                )
            elif trig is not None:
                kind = OrderType.STOP if price is None else OrderType.STOP_LIMIT
            else:
                kind = OrderType.MARKET if price is None else OrderType.LIMIT
        if (
            kind is OrderType.MARKET
            and trig is None
            and trail_spec is None
            and expire_ns is None
            and venue_type is None
            and not (post_only or reduce_only)
        ):
            # a plain market order: no combination below can refuse it, and the sink builds and
            # validates the order itself
            return self._sink.submit(symbol, side, abs(rounded), None, tif, tag, kind)
        spec = OrderSpec(
            trigger_price=trig,
            trail=trail_spec,
            post_only=post_only,
            reduce_only=reduce_only,
            expire_ts_ns=expire_ns,
            venue_type=venue_type,
        )
        Order(  # validates the combination of type, prices, trail, expiry and flags
            0, symbol, side, abs(rounded), kind, price, tif, 0, "", trig, trail_spec,
            post_only, reduce_only, expire_ns,
        )  # fmt: skip
        if spec.is_default:
            return self._sink.submit(symbol, side, abs(rounded), price, tif, tag, kind)
        return self._sink.submit(symbol, side, abs(rounded), price, tif, tag, kind, spec)

    def _trigger(
        self, symbol: str, side: Side, trigger: Decimal, kind: OrderType | None
    ) -> Decimal:
        """``trigger`` on the instrument's price grid: a touch order's rounded passively, a
        stop's by :func:`~vietquant.backtest.orders.stop_level`."""
        instrument, raw = self._instrument(symbol), _decimal(trigger, "trigger")
        if kind in TOUCH_TYPES:
            return instrument.round_price(raw, side)
        return stop_level(side, raw, instrument, self.price(symbol))

    def stop(
        self,
        symbol: str,
        quantity: Decimal,
        trigger: Decimal,
        *,
        limit: Decimal | None = None,
        tif: TimeInForce | str = TimeInForce.GTC,
        tag: str = "",
        expire: int | datetime | None = None,
        reduce_only: bool = False,
    ) -> int:
        """A stop order: a market order once ``trigger`` is crossed against the order's side
        (a sell stop when ``low <= trigger``), or a stop-limit with ``limit``.  A buy stop above
        the market is a breakout entry; pass ``reduce_only=True`` for a protective exit."""
        return self.order(
            symbol,
            quantity,
            limit=limit,
            tif=tif,
            tag=tag,
            type="stop" if limit is None else "stop_limit",
            trigger=trigger,
            expire=expire,
            reduce_only=reduce_only,
        )

    def trailing_stop(
        self,
        symbol: str,
        quantity: Decimal,
        trail: Trail | Decimal | int | str,
        *,
        activation: Decimal | None = None,
        limit_offset: Decimal | None = None,
        tif: TimeInForce | str = TimeInForce.GTC,
        tag: str = "",
        expire: int | datetime | None = None,
        reduce_only: bool = False,
    ) -> int:
        """A trailing stop: the level follows the best completed price by ``trail`` and the order
        triggers when the market crosses it.  ``activation`` delays trailing until that price is
        reached; ``limit_offset`` makes it a trailing stop-limit with the limit that far
        beyond the level."""
        act = None if activation is None else _decimal(activation, "activation")
        away = None if limit_offset is None else _decimal(limit_offset, "limit_offset")
        spec = _trail(trail, act, away)
        return self.order(
            symbol, quantity, tif=tif, tag=tag, trail=spec, expire=expire, reduce_only=reduce_only
        )

    def bracket(
        self,
        symbol: str,
        quantity: Decimal,
        *,
        entry: Decimal | None = None,
        stop: Decimal | None = None,
        target: Decimal | None = None,
        trail: Trail | Decimal | int | str | None = None,
        time_stop_bars: int | None = None,
        tif: TimeInForce | str = TimeInForce.GTC,
        tag: str = "",
        release: str = "on_fill",
        exit_group: str = "ouo",
    ) -> Bracket:
        """An entry (market, or limit at ``entry``) with protective exits released when it fills.

        ``stop`` is an absolute stop price, ``target`` an absolute take-profit limit, ``trail`` a
        trailing stop and ``time_stop_bars`` a market exit that many bars after the entry fills.
        The exits are reduce-only and form a group (``exit_group="ouo"`` reduces the others by
        every partial fill, ``"oco"`` cancels them); ``release="on_partial"`` sizes them to the
        entry's filled quantity as it fills. An exit fill cancels any unfilled entry remainder.
        Exits are first eligible on the bar after release; with ``on_fill`` a partial entry has
        no active protection while the parent is working. Returns a :class:`Bracket` of ids."""
        if stop is None and target is None and trail is None and time_stop_bars is None:
            raise ValueError("a bracket needs at least one of stop, target, trail, time_stop_bars")
        if exit_group not in ("ouo", "oco"):
            raise ValueError("exit_group must be 'ouo' or 'oco'")
        if time_stop_bars is not None and (
            isinstance(time_stop_bars, bool)
            or not isinstance(time_stop_bars, int)
            or time_stop_bars < 1
        ):
            raise ValueError("time_stop_bars must be a positive integer")
        instrument = self._instrument(symbol)
        rounded = instrument.round_quantity(quantity)
        if rounded == 0:
            return Bracket(0)
        long = rounded > 0
        reference = entry if entry is not None else self.price(symbol)
        if reference is not None:
            if stop is not None and (stop >= reference if long else stop <= reference):
                raise ValueError(f"the stop must be {'below' if long else 'above'} the entry price")
            if target is not None and (target <= reference if long else target >= reference):
                raise ValueError(
                    f"the target must be {'above' if long else 'below'} the entry price"
                )
        entry_id = self.order(symbol, rounded, limit=entry, tif=tif, tag=tag)
        if not entry_id:  # a wrapper (protections) refused the entry: no exits without it
            return Bracket(0)
        side = Side.SELL if long else Side.BUY
        size = abs(rounded)
        link = Contingency(ContingencyKind(exit_group), f"B{entry_id}", entry_id, release)
        suffix = f"{tag}:" if tag else ""

        def leg(kind: OrderType, name: str, **extra: object) -> int:
            spec = OrderSpec(reduce_only=True, contingency=link, **extra)  # type: ignore[arg-type]
            return self._sink.submit(
                symbol, side, size, None, TimeInForce.GTC, suffix + name, kind, spec
            )

        stop_id = target_id = trail_id = time_id = None
        if stop is not None:
            level = stop_level(side, _decimal(stop, "stop"), instrument, reference)
            stop_id = leg(OrderType.STOP, "stop", trigger_price=level)
        if target is not None:
            limit = instrument.round_price(_decimal(target, "target"), side)
            target_id = self._leg_limit(symbol, side, size, limit, suffix + "target", link)
        if trail is not None:
            t = _trail(trail)
            kind = OrderType.TRAILING_STOP_LIMIT if t.limit_offset else OrderType.TRAILING_STOP
            trail_id = leg(kind, "trail", trail=t)
        if time_stop_bars is not None:
            time_id = leg(OrderType.MARKET, "time_stop", wait_bars=time_stop_bars - 1)
        return Bracket(entry_id, stop_id, target_id, trail_id, time_id)

    def exit_after(self, symbol: str, quantity: Decimal, bars: int, *, tag: str = "") -> int:
        """A reduce-only market order for ``quantity`` (signed like :meth:`order`) that trades at
        the open of the ``bars``-th bar of the symbol after the current one (a time stop)."""
        if isinstance(bars, bool) or not isinstance(bars, int) or bars < 1:
            raise ValueError("bars must be a positive integer")
        instrument = self._instrument(symbol)
        rounded = instrument.round_quantity(quantity)
        if rounded == 0:
            return 0
        side = Side.BUY if rounded > 0 else Side.SELL
        spec = OrderSpec(reduce_only=True, wait_bars=bars - 1)
        return self._sink.submit(
            symbol, side, abs(rounded), None, TimeInForce.GTC, tag, OrderType.MARKET, spec
        )

    def _leg_limit(
        self, symbol: str, side: Side, size: Decimal, limit: Decimal, tag: str, link: Contingency
    ) -> int:
        spec = OrderSpec(reduce_only=True, contingency=link)
        return self._sink.submit(
            symbol, side, size, limit, TimeInForce.GTC, tag, OrderType.LIMIT, spec
        )

    def basket(
        self,
        legs: Sequence[Leg | tuple],
        *,
        all_or_none: bool = True,
        tif: TimeInForce | str = TimeInForce.GTC,
        tag: str = "",
    ) -> Basket:
        """Place several legs as one group (a combo or basket order).

        Each leg is a :class:`Leg` or a tuple ``(symbol, quantity)`` / ``(symbol, quantity,
        limit)`` with a signed quantity like :meth:`order`; a leg that rounds to zero lots is an
        error.  With ``all_or_none`` every leg must be fillable in full on the same bar or none
        fills (the venue's rejection of one leg, or a risk rule refusing it, ends the whole
        basket); without it the legs are independent orders that only share a group id for
        reporting.  The group's combined P&L is in ``BacktestResult.baskets``.  Legs are plain
        market or limit orders, first eligible at the next bar like any order."""
        if self.warming_up:
            raise RuntimeError("orders are blocked while the strategy is warming up")
        tif = _tif(tif)
        parsed: list[tuple[str, Decimal, Decimal | None, Instrument]] = []
        for leg in legs:
            symbol, quantity, *rest = leg
            instrument = self._instrument(symbol)
            rounded = instrument.round_quantity(_decimal(quantity, f"{symbol} quantity"))
            if rounded == 0:
                raise ValueError(f"basket leg {symbol} rounds to zero lots")
            limit = None if not rest or rest[0] is None else _decimal(rest[0], f"{symbol} limit")
            parsed.append((symbol, rounded, limit, instrument))
        if not parsed:
            raise ValueError("a basket needs at least one leg")
        group = f"BK{self.ts_ns}-{self._baskets}"
        self._baskets += 1
        link = BasketLink(group, len(parsed), all_or_none)
        spec = OrderSpec(basket=link)
        ids: list[int] = []
        for symbol, rounded, limit, instrument in parsed:
            side = Side.BUY if rounded > 0 else Side.SELL
            price = None if limit is None else instrument.round_price(limit, side)
            kind = OrderType.MARKET if price is None else OrderType.LIMIT
            order_id = self._sink.submit(symbol, side, abs(rounded), price, tif, tag, kind, spec)
            if not order_id:  # a wrapper refused the leg: no half basket
                for placed in ids:
                    self._sink.cancel(placed)
                return Basket(group, ())
            ids.append(order_id)
        return Basket(group, tuple(ids))

    def oco(self, *order_ids: int) -> str:
        """Link open orders so that a fill (even partial) of any cancels the others.  Returns the
        group id."""
        return self._link(ContingencyKind.OCO, order_ids)

    def ouo(self, *order_ids: int) -> str:
        """Link open orders so that a fill of any reduces the others by the filled quantity
        (cancelling them at zero).  Returns the group id."""
        return self._link(ContingencyKind.OUO, order_ids)

    def _link(self, kind: ContingencyKind, order_ids: tuple[int, ...]) -> str:
        link = getattr(self._sink, "link", None)
        if link is None:
            raise NotImplementedError("this order sink does not support contingent orders")
        return link(kind, tuple(order_ids))

    def modify(
        self,
        order_id: int,
        *,
        price: Decimal | None = None,
        quantity: Decimal | None = None,
        trigger: Decimal | None = None,
    ) -> bool:
        """Amend an open order: ``price`` (limit), ``quantity`` (the new total, a magnitude) or
        ``trigger``.  The venue's lot and tick rules apply at once and its band check again at
        the next bar; the order loses its queue priority and next acts at the next bar.  Returns
        ``False`` (the reason is in the order history) if the amendment is refused."""
        found = next((o for o in self._sink.open_orders(None) if o.id == order_id), None)
        modify = getattr(self._sink, "modify", None)
        if found is None or modify is None:
            return False
        instrument = self._instrument(found.symbol)
        return modify(
            order_id,
            limit_price=None
            if price is None
            else instrument.round_price(_decimal(price, "price"), found.side),
            quantity=None if quantity is None else instrument.round_quantity(abs(quantity)),
            trigger_price=None
            if trigger is None
            else self._trigger(found.symbol, found.side, trigger, found.type),
        )

    def order_target_risk(self, symbol: str, risk_fraction: float, stop_distance: Decimal) -> int:
        """Size a position so that a move of ``stop_distance`` (price units per share) against it
        loses ``risk_fraction`` of current equity; a negative fraction goes short.  Moves to that
        target quantity (rounded to lots) and returns the order id, or 0 if nothing is needed."""
        instrument = self._instrument(symbol)
        distance = _decimal(stop_distance, "stop_distance")
        if distance <= 0:
            raise ValueError("stop_distance must be positive")
        if not math.isfinite(risk_fraction) or risk_fraction == 0 or abs(risk_fraction) > 1:
            raise ValueError("risk_fraction must be finite, nonzero and within [-1, 1]")
        fraction = Decimal(str(abs(risk_fraction)))
        quantity = self.portfolio.equity * fraction / (distance * instrument.multiplier)
        return self.order_target_quantity(symbol, quantity if risk_fraction > 0 else -quantity)

    def order_exclusive(self, symbol: str, target: Decimal, **kwargs: object) -> int:
        """Cancel every open order of ``symbol`` and move to the ``target`` position (a signed
        quantity) with one order, so a new signal replaces the old one (backtesting.py's
        exclusive orders).  ``kwargs`` are those of :meth:`order` (``limit``, ``tag``, ...)."""
        instrument = self._instrument(symbol)
        for open_order in self._sink.open_orders(symbol):
            self._sink.cancel(open_order.id)
        delta = instrument.round_quantity(target) - self._held(symbol)
        return self._net_order(symbol, delta, **kwargs)

    def order_target_quantity(self, symbol: str, target: Decimal) -> int:
        instrument = self._instrument(symbol)
        target = _decimal(target, "target")
        planned = self._held(symbol) + self._working(symbol)
        return self._net_order(symbol, instrument.round_quantity(target) - planned)

    def _net_order(self, symbol: str, delta: Decimal, **kwargs: object) -> int:
        """Order ``delta`` (a change of the *net* position).  Under ``oms="hedging"`` the opposite
        leg is closed first with a reduce-only order and only the rest opens or adds to the leg
        on the order's side, so a target never opens a short leg just to get flat.  Returns the
        first order id (0 if nothing was ordered)."""
        if delta == 0 or not getattr(self._sink, "hedging", False):
            return self.order(symbol, delta, **kwargs)  # type: ignore[arg-type]
        long, short = self.legs(symbol)
        sign = 1 if delta > 0 else -1
        close = min(abs(delta), short if delta > 0 else long)
        first = 0
        if close > 0:
            first = self.order(symbol, sign * close, **{**kwargs, "reduce_only": True})  # type: ignore[arg-type]
        rest = abs(delta) - close
        if rest > 0:
            plain = {k: v for k, v in kwargs.items() if k != "reduce_only"}
            order_id = self.order(symbol, sign * rest, **plain)  # type: ignore[arg-type]
            first = first or order_id
        return first

    def order_target_value(self, symbol: str, value: Decimal) -> int:
        """Target signed notional at the last close; 0 if the symbol has no price yet."""
        price = self.price(symbol)
        if price is None:
            return 0
        target = value / (price * self._instrument(symbol).multiplier)
        return self.order_target_quantity(symbol, target)

    def order_target_percent(self, symbol: str, percent: float) -> int:
        """Target signed fraction of current equity."""
        if isinstance(percent, bool) or not math.isfinite(percent):
            raise ValueError("percent must be a finite number")
        return self.order_target_value(symbol, self.portfolio.equity * Decimal(str(percent)))

    def rebalance(self, weights: Mapping[str, float]) -> list[int]:
        """Move to target equity fractions; held symbols missing from ``weights`` are closed.

        Symbols without a price yet are skipped.  Returns the ids of submitted orders."""
        for symbol, weight in weights.items():
            self._instrument(symbol)
            if not math.isfinite(weight):
                raise ValueError("weights must be finite")
        targets = {p.symbol: 0.0 for p in self.portfolio.positions} | dict(weights)
        ids = (self.order_target_percent(s, w) for s, w in sorted(targets.items()))
        return [order_id for order_id in ids if order_id]

    def cancel(self, order_id: int) -> bool:
        return self._sink.cancel(order_id)

    def open_orders(self, symbol: str | None = None) -> tuple[Order, ...]:
        return self._sink.open_orders(symbol)

    def is_listed(self, symbol: str) -> bool:
        """Whether ``symbol`` is listed today (the venue date of its rules, else UTC).

        Needs ``BacktestConfig.universe``; raises ``RuntimeError`` without one."""
        universe, day = self._universe(symbol)
        return universe.is_listed(symbol, day)

    def listed(self, market: str | None = None) -> tuple[str, ...]:
        """Symbols listed today (optionally only on ``market``), sorted."""
        universe, day = self._universe(None)
        return universe.listed(day, market)

    def members(self, index: str) -> tuple[str, ...]:
        """Members of ``index`` today, sorted (point in time, so delisted names are included
        while they were members)."""
        universe, day = self._universe(None)
        return universe.members(index, day)

    def _universe(self, symbol: str | None) -> tuple[Universe, date]:
        at = getattr(self._sink, "universe_at", None)
        found = None if at is None else at(self.ts_ns, symbol)
        if found is None:
            raise RuntimeError(
                "this run has no universe: set BacktestConfig.universe to use "
                "is_listed(), listed() and members()"
            )
        return found

    def macro(self, name: str) -> float | None:
        """Value of the configured macro series ``name`` visible at this bar's close, or ``None``
        when nothing was published yet (point in time: the feed answers as of ``ts_ns``).

        Needs ``BacktestConfig.macro``; raises ``RuntimeError`` without one and ``KeyError``
        (listing the names) for an unknown ``name``."""
        get = getattr(self._sink, "macro_provider", None)
        provider = None if get is None else get()
        if provider is None:
            raise RuntimeError(
                "this run has no macro data: set BacktestConfig.macro (lab: the 'macro' block) "
                "to use macro()"
            )
        names = provider.names()
        if name not in names:
            raise KeyError(f"unknown macro series {name!r}; available: {list(names)}")
        return provider.value(name, self.ts_ns)

    def record(self, **values: float) -> None:
        """Attach named float series points to this timestamp."""
        if not all(math.isfinite(v) for v in values.values()):
            raise ValueError("recorded values must be finite")
        self._sink.record(self.ts_ns, values)

    def _instrument(self, symbol: str) -> Instrument:
        try:
            return self.instruments[symbol]
        except KeyError:
            raise ValueError(f"unknown symbol {symbol!r}") from None

    def _held(self, symbol: str) -> Decimal:
        return self.portfolio.position(symbol).quantity

    def _working(self, symbol: str) -> Decimal:
        """Signed quantity still to fill on the strategy's plain resting entry orders of
        ``symbol`` (zero for an order channel that does not report it): ``order_target_*`` aims at
        position plus these, so re-issuing a target while an order is working adds nothing."""
        working = getattr(self._sink, "working_quantity", None)
        return Decimal(0) if working is None else working(symbol)


def _warm_gate(fn: Callable[..., None]) -> Callable[..., None]:
    """``on_bar`` that does nothing while the strategy is warming up."""

    @functools.wraps(fn)
    def on_bar(self: Strategy, ctx: Context) -> None:
        if not self.__dict__.get("_vq_warm"):
            fn(self, ctx)

    on_bar._vq_gated = True  # type: ignore[attr-defined]
    return on_bar


class _Decl:
    """What a strategy declared outside a run (kept across runs)."""

    __slots__ = ("consolidators", "frames", "schedules", "warmup")

    def __init__(self) -> None:
        self.frames: list[Informative] = []
        self.schedules: list[tuple[object, Callable[[Context], object]]] = []
        self.consolidators: list[tuple[str, Consolidator, Callable[[Context, Bar], object]]] = []
        self.warmup: WarmupSpec | None = None


class Strategy(ABC):
    """Base class; ``params`` reports the validated constructor arguments.

    Time features (see ``docs/strategies.md``): :meth:`informative` declares higher timeframes
    read with ``ctx.history(..., timeframe=)`` / ``ctx.bar(..., timeframe=)``, :meth:`schedule`
    runs a function on calendar rules, :meth:`set_warmup` (or ``warmup_bars``) withholds
    ``on_bar`` for the first bars, :meth:`consolidate` feeds a consolidator, and
    ``on_open_position`` / ``on_close_position`` / ``on_increased`` / ``on_reduced`` report
    position changes.  Declare in ``__init__`` or ``on_start``."""

    name: str = "strategy"
    warmup_bars: ClassVar[int] = 0
    timeframes: ClassVar[Sequence[str]] = ()

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        fn = cls.__dict__.get("on_bar")
        if fn is not None and not getattr(fn, "_vq_gated", False):
            cls.on_bar = _warm_gate(fn)  # type: ignore[method-assign]

    def __init__(self, **params: object) -> None:
        self._params = params

    @property
    def params(self) -> dict[str, object]:
        return dict(self._params)

    def on_start(self, ctx: Context) -> None:  # noqa: B027
        """Called once before the first bar; resets any per-run state."""

    @abstractmethod
    def on_bar(self, ctx: Context) -> None:
        """Called after each bar closes and the portfolio is marked."""

    def on_fill(self, ctx: Context, fill: Fill) -> None:  # noqa: B027
        """Called when an order of this strategy executes."""

    def on_end(self, ctx: Context) -> None:  # noqa: B027
        """Called once after the last bar."""

    def on_warmup(self, ctx: Context) -> None:  # noqa: B027
        """Called instead of ``on_bar`` while warming up: update indicators here (orders are
        refused)."""

    def on_open_position(self, ctx: Context, fill: Fill) -> None:  # noqa: B027
        """A fill took ``fill.symbol`` from flat to a position (also the opening half of a flip)."""

    def on_close_position(self, ctx: Context, fill: Fill) -> None:  # noqa: B027
        """A fill took the position to flat (also the closing half of a flip)."""

    def on_increased(self, ctx: Context, fill: Fill) -> None:  # noqa: B027
        """A fill grew an open position on the same side."""

    def on_reduced(self, ctx: Context, fill: Fill) -> None:  # noqa: B027
        """A fill shrank an open position without closing it."""

    # -- time features -----------------------------------------------------------------

    def _vq_decl(self) -> _Decl:
        decl = self.__dict__.get("_vq_decl_")
        if decl is None:
            decl = vars(self)["_vq_decl_"] = _Decl()
        return decl

    def _vq_live(self) -> tuple[TimeState, object] | None:
        found = self.__dict__.get("_vq_run")
        return found

    def informative(
        self,
        timeframe: str,
        symbols: Sequence[str] | None = None,
        *,
        calendar: object = None,
        auctions: str = "merge",
    ) -> None:
        """Declare a higher timeframe (``"5min"``, ``"1h"``, ``"1d"``, ``"1w"``, ``"1mo"``).

        ``ctx.history(symbol, n, field, timeframe=...)`` and ``ctx.bar(symbol, timeframe=...)``
        then see only *completed* bars of it.  ``symbols`` limits the tracked symbols (default
        all).  ``calendar`` (a market id such as ``"vn.hose"``, ``MarketRules``, a
        ``TradingCalendar`` or a ``{symbol: ...}`` mapping) makes buckets follow the exchange's
        sessions (a 1h bar never spans lunch, a 1d bar closes at the last session end);
        without it buckets sit on the UTC grid of :func:`vietquant.data.io.resample_bars`.
        ``auctions`` (``"merge"``, ``"separate"``, ``"exclude"``) is how auction sessions are
        treated with a calendar."""
        spec = Informative(
            canonical_timeframe(timeframe),
            None if symbols is None else tuple(symbols),
            calendar,
            auctions,
        )
        make_time_bars(spec, "PROBE")  # reject a bad rule or calendar at once
        live = self._vq_live()
        if live is None:
            self._vq_decl().frames.append(spec)
        else:
            live[0].add_frame(spec)

    def schedule(
        self,
        date_rule: DateRule | str | None,
        time_rule: TimeRule | str | None,
        fn: Callable[[Context], object],
        *,
        calendar: object = None,
    ) -> None:
        """Call ``fn(ctx)`` on a calendar rule, before ``on_bar`` of the bar that reaches it.

        ``date_rule`` is a :class:`~vietquant.core.schedule.DateRule` (``month_end()``,
        ``week_start()``, ...), its text form, or ``None`` for every trading day; ``time_rule``
        a :class:`~vietquant.core.schedule.TimeRule` (``at("14:30")``, ``before_close(15)``,
        ``every(60)``), ``"HH:MM"`` or ``None`` (the whole day: first bar of the date).  It
        fires on the first bar at or after the rule time (LEAN's backtest semantics); the same
        rule fires on the same bars in a backtest and in the runtime.  ``calendar`` is a market
        id, calendar object or ``None`` (Monday-Friday, UTC).  Fires during warm-up are
        dropped."""
        schedule = make_schedule(date_rule, time_rule, calendar=calendar)
        if not callable(fn):
            raise ValueError("fn must be callable")
        live = self._vq_live()
        if live is None:
            self._vq_decl().schedules.append((schedule, fn))
        else:
            state = live[0]
            state.add_schedule(state.owner_of(self), schedule, fn)

    def set_warmup(self, bars: int, timeframe: str | None = None) -> None:
        """Withhold ``on_bar`` (calling ``on_warmup`` instead) for the first ``bars`` steps, or,
        with ``timeframe``, until every tracked symbol has ``bars`` completed bars of that
        (declared) timeframe.  Schedules do not fire and orders are refused meanwhile; frames
        and consolidators keep updating."""
        self._vq_decl().warmup = check_warmup(bars, timeframe)
        live = self.__dict__.get("_vq_run")
        if live is not None:
            live[0].warm_dirty = True

    def consolidate(
        self,
        symbol: str,
        consolidator: Consolidator,
        handler: Callable[[Context, Bar], object],
    ) -> None:
        """As :meth:`Context.consolidate`, but declared up front (``__init__`` or ``on_start``);
        the consolidator is reset at the start of every run."""
        live = self._vq_live()
        if live is None:
            self._vq_decl().consolidators.append((symbol, consolidator, handler))
        else:
            state = live[0]
            state.add_consolidator(state.owner_of(self), symbol, consolidator, handler)

    def _vq_warmup_spec(self):
        own = self.__dict__
        decl = own.get("_vq_decl_")
        spec = None if decl is None else decl.warmup
        if spec is not None:
            return spec
        n = type(self).warmup_bars
        cached = own.get("_vq_wspec")
        if cached is not None and cached[0] is n:  # the class default is read once per value
            return cached[1]
        spec = check_warmup(n, None)
        vars(self)["_vq_wspec"] = (n, spec)
        return spec

    def _vq_inner(self) -> Strategy | None:
        """The strategy this one wraps (attribute ``inner`` or ``_inner``), if any."""
        for name in ("inner", "_inner"):
            found = self.__dict__.get(name)
            if isinstance(found, Strategy):
                return found
        return None

    def _vq_wrap_inner(self, ctx: Context) -> Context:
        """The context the wrapped strategy gets when this one hands it ``ctx``; wrappers that
        guard or tap the order channel override this (``ProtectedStrategy``)."""
        return ctx

    def _vq_collect(self, state: TimeState, wrap: Callable[[Context], Context]) -> None:
        owner = state.add_owner(self, wrap)
        own = vars(self)
        own["_vq_run"] = (state, owner)
        own["_vq_warm"] = False
        decl = self._vq_decl()
        for tf in self.timeframes:
            state.add_frame(Informative(canonical_timeframe(tf)))
        for spec in decl.frames:
            state.add_frame(spec)
        for schedule, fn in decl.schedules:
            state.add_schedule(owner, schedule, fn)  # type: ignore[arg-type]
        for symbol, consolidator, handler in decl.consolidators:
            consolidator.reset()
            state.add_consolidator(owner, symbol, consolidator, handler)
        inner = self._vq_inner()
        if inner is not None:
            inner._vq_collect(state, lambda ctx, w=wrap: self._vq_wrap_inner(w(ctx)))

    def _vq_start(self, ctx: Context) -> TimeState:
        """Engine hook, called before ``on_start``: build this run's :class:`TimeState`."""
        state = TimeState()
        self._vq_collect(state, lambda c: c)
        return state


def _check_gross(gross: float) -> None:
    if not (math.isfinite(gross) and gross > 0):
        raise ValueError("gross must be positive and finite")


def _check_positive_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _resolve(ctx: Context, symbols: Iterable[str] | None) -> tuple[str, ...]:
    chosen = tuple(symbols) if symbols is not None else ctx.symbols
    unknown = sorted(set(chosen) - set(ctx.symbols))
    if unknown:
        raise ValueError(f"unknown symbols: {', '.join(unknown)}")
    return chosen


def _mean(values: Sequence[Decimal]) -> Decimal:
    return sum(values, Decimal(0)) / len(values)


class _RunningSum:
    """Sum of the last ``window`` values of each symbol's column, updated in O(1) per bar.

    The sums are exact: every update runs under a context that traps rounding, so a value is
    only returned when it equals the left-to-right ``sum()`` of the window (all values are
    positive, so that sum is exact whenever the final value fits the context's precision).  When
    an update would round, ``get`` returns ``None`` for that symbol from then on and the caller
    uses the direct formula, which keeps results identical to recomputing every bar."""

    __slots__ = ("_add", "_state", "_sub", "_window")

    def __init__(self, window: int) -> None:
        current = getcontext()
        exact = DecimalContext(
            prec=current.prec,
            rounding=current.rounding,
            Emin=current.Emin,
            Emax=current.Emax,
            traps=[Inexact],
        )
        self._add, self._sub = exact.add, exact.subtract
        self._window = window
        self._state: dict[str, tuple[int, Decimal, list[Decimal]] | None] = {}

    def get(self, symbol: str, column: list[Decimal], hi: int) -> Decimal | None:
        """Sum of ``column[hi - window : hi]`` (needs ``hi >= window``), or ``None``."""
        window, add = self._window, self._add
        state = self._state.get(symbol, ())
        if state is None:
            return None
        try:
            if state and state[2] is column and state[0] <= hi:
                start, total, _ = state
                for i in range(start, hi):
                    total = add(self._sub(total, column[i - window]), column[i])
            else:
                total = Decimal(0)
                for value in column[hi - window : hi]:
                    total = add(total, value)
        except Inexact:
            self._state[symbol] = None
            return None
        self._state[symbol] = (hi, total, column)
        return total


class _Series:
    """Per-symbol ``convert(value)`` of a column, extended by one conversion per new bar."""

    __slots__ = ("_convert", "_values")

    def __init__(self, convert: Callable[[Decimal], float]) -> None:
        self._convert = convert
        self._values: dict[str, tuple[list[Decimal], list[float]]] = {}

    def upto(self, symbol: str, column: list[Decimal], hi: int) -> list[float]:
        """Converted values; at least the first ``hi`` entries are valid."""
        cached = self._values.get(symbol)
        if (
            cached is None or cached[0] is not column
        ):  # first use, or a provider with no stable column
            cached = self._values[symbol] = (column, [])
        values = cached[1]
        convert = self._convert
        for i in range(len(values), hi):
            values.append(convert(column[i]))
        return values


class BuyAndHold(Strategy):
    """Invest ``gross`` of equity once, split by relative ``weights`` (equal by default)."""

    name = "buy_and_hold"

    def __init__(self, weights: Mapping[str, float] | None = None, gross: float = 0.95) -> None:
        _check_gross(gross)
        if weights is not None and (
            not weights or not all(math.isfinite(w) and w > 0 for w in weights.values())
        ):
            raise ValueError("weights must be nonempty with positive finite values")
        super().__init__(weights=dict(weights) if weights else None, gross=gross)
        self._weights = dict(weights) if weights else None
        self._gross = gross
        self._targets: dict[str, float] = {}

    def on_start(self, ctx: Context) -> None:
        symbols = _resolve(ctx, self._weights.keys() if self._weights else None)
        raw = self._weights or dict.fromkeys(symbols, 1.0)
        total = sum(raw.values())
        self._targets = {s: self._gross * w / total for s, w in raw.items()}

    def on_bar(self, ctx: Context) -> None:
        for symbol in sorted(self._targets):
            if ctx.price(symbol) is not None:
                ctx.order_target_percent(symbol, self._targets.pop(symbol))


class SmaCrossover(Strategy):
    """Long while the fast SMA exceeds the slow SMA, otherwise flat; equal capital per symbol."""

    name = "sma_crossover"

    def __init__(
        self,
        fast: int = 20,
        slow: int = 50,
        symbols: Sequence[str] | None = None,
        gross: float = 0.95,
    ) -> None:
        _check_positive_int(fast, "fast")
        _check_positive_int(slow, "slow")
        _check_gross(gross)
        if fast >= slow:
            raise ValueError("fast must be smaller than slow")
        super().__init__(
            fast=fast, slow=slow, symbols=None if symbols is None else list(symbols), gross=gross
        )
        self._fast, self._slow, self._gross = fast, slow, gross
        self._selection = None if symbols is None else tuple(symbols)
        self._universe: tuple[str, ...] = ()
        self._long: set[str] = set()
        self._fast_sums = _RunningSum(fast)
        self._slow_sums = _RunningSum(slow)

    def on_start(self, ctx: Context) -> None:
        self._universe = _resolve(ctx, self._selection)
        self._long = set()
        self._fast_sums = _RunningSum(self._fast)
        self._slow_sums = _RunningSum(self._slow)

    def on_bar(self, ctx: Context) -> None:
        fast, slow = self._fast, self._slow
        for symbol in self._universe:
            closes, hi = ctx.view(symbol, n=self._slow)
            if hi < slow:
                continue
            fast_sum = self._fast_sums.get(symbol, closes, hi)
            slow_sum = self._slow_sums.get(symbol, closes, hi)
            if fast_sum is None or slow_sum is None:  # a sum that needs rounding: direct formula
                want_long = _mean(closes[hi - fast : hi]) > _mean(closes[hi - slow : hi])
            else:
                want_long = fast_sum / fast > slow_sum / slow
            if want_long == (symbol in self._long):
                continue
            weight = self._gross / len(self._universe) if want_long else 0.0
            ctx.order_target_percent(symbol, weight)
            (self._long.add if want_long else self._long.discard)(symbol)


class _Periodic(Strategy):
    """Rebalance every ``rebalance_every`` bars, first as soon as weights are computable."""

    def __init__(self, rebalance_every: int, **params: object) -> None:
        _check_positive_int(rebalance_every, "rebalance_every")
        super().__init__(rebalance_every=rebalance_every, **params)
        self._every = rebalance_every
        self._since: int | None = None

    def on_start(self, ctx: Context) -> None:
        self._since = None

    def on_bar(self, ctx: Context) -> None:
        if self._since is not None:
            self._since += 1
            if self._since < self._every:
                return
        weights = self._weights(ctx)
        if weights is not None:
            ctx.rebalance(weights)
            self._since = 0

    @abstractmethod
    def _weights(self, ctx: Context) -> dict[str, float] | None:
        """Target weights, or ``None`` while history is insufficient."""


class CrossSectionalMomentum(_Periodic):
    """Long the ``top`` and optionally short the ``bottom`` symbols by past return.

    Score = close[t - skip] / close[t - lookback] - 1.  With ``bottom > 0`` the book is
    dollar-neutral: ``gross / 2`` long and ``gross / 2`` short, equally weighted per leg.
    """

    name = "xs_momentum"

    def __init__(
        self,
        lookback: int = 126,
        skip: int = 21,
        top: int = 3,
        bottom: int = 0,
        rebalance_every: int = 21,
        gross: float = 0.95,
    ) -> None:
        _check_positive_int(lookback, "lookback")
        _check_positive_int(top, "top")
        _check_gross(gross)
        if not (isinstance(skip, int) and 0 <= skip < lookback):
            raise ValueError("skip must satisfy 0 <= skip < lookback")
        if not (isinstance(bottom, int) and bottom >= 0):
            raise ValueError("bottom must be a nonnegative integer")
        super().__init__(
            rebalance_every, lookback=lookback, skip=skip, top=top, bottom=bottom, gross=gross
        )
        self._lookback, self._skip, self._top, self._bottom = lookback, skip, top, bottom
        self._gross = gross

    def _weights(self, ctx: Context) -> dict[str, float] | None:
        scores = {}
        for symbol in ctx.symbols:
            closes, hi = ctx.view(symbol, n=self._lookback + 1)
            if hi >= self._lookback + 1:
                scores[symbol] = (
                    float(closes[hi - 1 - self._skip] / closes[hi - 1 - self._lookback]) - 1.0
                )
        if len(scores) < self._top + self._bottom:
            return None
        ranked = sorted(scores, key=lambda s: (scores[s], s))
        leg = self._gross / 2 if self._bottom else self._gross
        weights = {s: leg / self._top for s in ranked[-self._top :]}
        if self._bottom:
            weights |= {s: -leg / self._bottom for s in ranked[: self._bottom]}
        return weights


class ZScoreMeanReversion(Strategy):
    """Fade z-score extremes: long at z <= -entry, short at z >= entry, flat at |z| <= exit."""

    name = "zscore_reversion"

    def __init__(
        self,
        window: int = 20,
        entry: float = 2.0,
        exit: float = 0.5,
        symbols: Sequence[str] | None = None,
        gross: float = 0.95,
        long_only: bool = False,
    ) -> None:
        _check_positive_int(window, "window")
        _check_gross(gross)
        if window < 2:
            raise ValueError("window must be at least 2")
        if not (math.isfinite(entry) and math.isfinite(exit) and entry > exit >= 0):
            raise ValueError("require entry > exit >= 0")
        super().__init__(
            window=window,
            entry=entry,
            exit=exit,
            symbols=None if symbols is None else list(symbols),
            gross=gross,
            long_only=long_only,
        )
        self._window, self._entry, self._exit = window, entry, exit
        self._gross, self._long_only = gross, long_only
        self._selection = None if symbols is None else tuple(symbols)
        self._universe: tuple[str, ...] = ()
        self._state: dict[str, int] = {}
        self._floats = _Series(float)

    def on_start(self, ctx: Context) -> None:
        self._universe = _resolve(ctx, self._selection)
        self._state = {}
        self._floats = _Series(float)

    def on_bar(self, ctx: Context) -> None:
        for symbol in self._universe:
            z = self._zscore(ctx, symbol)
            if z is None:
                continue
            held = self._state.get(symbol, 0)
            target = self._next_state(held, z)
            if target != held:
                self._state[symbol] = target
                ctx.order_target_percent(symbol, target * self._gross / len(self._universe))

    def _zscore(self, ctx: Context, symbol: str) -> float | None:
        closes, hi = ctx.view(symbol, n=self._window)
        if hi < self._window:
            return None
        values = self._floats.upto(symbol, closes, hi)[hi - self._window : hi]
        mean = math.fsum(values) / len(values)
        variance = math.fsum((v - mean) ** 2 for v in values) / (len(values) - 1)
        return (values[-1] - mean) / math.sqrt(variance) if variance > 0 else None

    def _next_state(self, held: int, z: float) -> int:
        if z <= -self._entry:
            return 1
        if z >= self._entry and not self._long_only:
            return -1
        return 0 if abs(z) <= self._exit else held


class InverseVolatility(_Periodic):
    """Weights proportional to inverse realized volatility of log returns, summing to ``gross``."""

    name = "inverse_volatility"

    def __init__(self, window: int = 60, rebalance_every: int = 21, gross: float = 0.95) -> None:
        _check_positive_int(window, "window")
        _check_gross(gross)
        if window < 2:
            raise ValueError("window must be at least 2")
        super().__init__(rebalance_every, window=window, gross=gross)
        self._window, self._gross = window, gross
        self._logs = _Series(lambda close: math.log(float(close)))

    def on_start(self, ctx: Context) -> None:
        super().on_start(ctx)
        self._logs = _Series(lambda close: math.log(float(close)))

    def _weights(self, ctx: Context) -> dict[str, float] | None:
        inverse = {}
        for symbol in ctx.symbols:
            closes, hi = ctx.view(symbol, n=self._window + 1)
            if hi < self._window + 1:
                continue
            logs = self._logs.upto(symbol, closes, hi)[hi - self._window - 1 : hi]
            returns = [b - a for a, b in zip(logs, logs[1:], strict=False)]
            mean = math.fsum(returns) / len(returns)
            variance = math.fsum((r - mean) ** 2 for r in returns) / (len(returns) - 1)
            if variance > 0:
                inverse[symbol] = 1.0 / math.sqrt(variance)
        if not inverse:
            return None
        total = sum(inverse.values())
        return {s: self._gross * v / total for s, v in inverse.items()}


STRATEGIES: dict[str, type[Strategy]] = {
    cls.name: cls
    for cls in (
        BuyAndHold,
        SmaCrossover,
        CrossSectionalMomentum,
        ZScoreMeanReversion,
        InverseVolatility,
    )
}


def build_strategy(name: str, params: Mapping[str, object]) -> Strategy:
    """Instantiate a built-in or plugin strategy (see :mod:`vietquant.plugins`).

    Unknown names, failed plugin loads and invalid parameters raise ``ValueError``.
    """
    from vietquant.plugins import strategies

    cls = strategies.get(name)
    try:
        return cls(**params)
    except TypeError as exc:
        raise ValueError(f"invalid parameters for {name}: {exc}") from None
