"""Executors: order-lifecycle state machines on top of the conditional-order layer.

A *controller* decides **what** to do (enter here, grid this range, stop that executor); an
*executor* owns **how** the orders are managed until the position is closed.  The design follows
Hummingbot's Strategy V2 (position / DCA / grid executors, an orchestrator that aggregates PnL and
close types) and freqtrade's position adjustment, and it is built on the order types of
:mod:`vietquant.backtest.orders`: every executor emits ordinary stop, limit, trailing-stop and
at-close orders, so every venue rule (lots, tick ladder, price band, T+n settlement, locked bars,
emulated stops, short-sale bans) still applies and the exit semantics are *exactly* those of the
bar engine and the triple-barrier labels (:func:`vietquant.features.labels.triple_barrier`).

Engine independence
-------------------
Executors talk to an :class:`ExecutorPort` (submit / cancel / modify / link, a last price, rounding
and the venue rules).  :class:`ContextPort` implements it on the strategy ``Context`` (bar engine);
:mod:`vietquant.runtime.executors` implements it on a runtime ``Strategy`` (simulated, paper and
live venues).  The state machines are the same code in both places, so a scripted bar series gives
the same orders and fills in both.

Executors
---------
* :class:`PositionExecutor`: one entry (market / limit / limit-maker) and a *triple barrier*:
  stop loss, take profit, time limit, plus a trailing stop with optional activation.
* :class:`DcaExecutor`: a ladder of entries (limit orders resting at the level prices, or market
  orders when the price crosses a level) with take profit, stop loss and a maximum loss measured
  from the **average price** of the filled levels; the exits are re-priced after every level fill.
* :class:`GridExecutor`: levels between ``start_price`` and ``end_price``; each level is a buy
  limit (sell for a short grid) that, once filled, gets a take-profit limit; levels cycle through
  ``NOT_ACTIVE -> OPEN_ORDER_PLACED -> OPEN_ORDER_FILLED -> CLOSE_ORDER_PLACED -> COMPLETE``.

Semantics shared with the engine (see ``docs/orders.md``)
---------------------------------------------------------
* Exits created by a fill are first eligible at the **next bar**; the barrier levels are anchored
  at the entry fill price (position executor) or the average price (DCA).
* A time limit of ``V`` bars holds the position for ``V`` bars: the entry fills at the open of bar
  ``k`` and the exit fills at the **close** of bar ``k + V - 1`` (``time_limit_order="close"``, an
  at-close order, the label's vertical barrier) or at the open of bar ``k + V``
  (``time_limit_order="open"``, a market order).
* T+n settlement: exits are reduce-only orders that the venue keeps **pending** until the shares
  are sellable; the executor stays ``RUNNING`` and reports ``settlement_blocked_until`` (the
  release date of :func:`vietquant.markets.vn_history.share_release` under the rules in force on
  the fill's trade date, so a 2019 HOSE fill is T+3 like the engine's lot).
* Dated rules: :class:`ContextPort` sizes and rounds with the rules the engine applies to the
  symbol on the current bar (the rulebook version of that venue date and the stock status), so a
  2019 entry rounds to that year's board lot, not to today's.
* A short executor on a venue whose rules forbid short selling is rejected before any order is
  sent, with the venue's reason (``short selling not allowed on vn.hose``).
* A venue that does not enforce reduce-only itself (:meth:`ExecutorPort.enforces_reduce_only`
  false: a broker that ignores the flag) could fill a working exit and a closing order alike and
  flip the position.  There a time limit or :meth:`Executor.stop` first cancels the executor's
  other orders and sends the closing market order as soon as the venue has confirmed every
  cancel, sized by what is still held.  A cancel still unconfirmed is asked again at each bar
  (at most once a second on ticks); after ``_MAX_CLOSE_TRIES`` rounds the executor fails with a
  warning and the position stays open.  The bar engine and the simulated venue enforce
  reduce-only, so their orders do not change.
* A refused closing order is sent again at the next bar (at most once a second on ticks), up to
  ``_MAX_CLOSE_TRIES`` times; a time limit whose market exit is refused closes the same way.
* A venue that cannot keep a stop, stop-limit, market-if-touched or trailing order
  (:meth:`ExecutorPort.holds_conditional` false: a broker that does not take them) gets no such
  exit order: the executor keeps the level and watches it on its own symbol's market data made
  and received after the level was set: on each tick (:meth:`ExecutorPort.tick`: the newest of
  trade, quote and book; a quote at its mid when it is at most ``_NARROW`` wide, a one-sided
  or wider one only for a stop it shows passed on two ticks in a row) or on each new bar (the
  first one that closes after the level was set at its close only, later bars at their low and
  high), with the trailing arithmetic of :mod:`vietquant.backtest.orders`.  A level reached
  closes the executor like :meth:`Executor.stop`, with that exit's close type.  A resized exit
  order the venue cannot amend is cancelled and sent again; where the venue does not enforce
  reduce-only, once the old one's cancel is confirmed.  The bar engine and the simulated venue
  keep every conditional order, so their orders do not change.
* A venue that refuses what it cannot fill yet (:meth:`ExecutorPort.exit_room` not ``None``: a
  broker) gets an exit only when it can take it: the shares settled, a session that takes the
  order type, no kill switch, a limit inside today's price band, at most one order's worth at
  a time.  A wait sends nothing and is noted once (:attr:`Executor.notes`); the host's alarm at
  :attr:`Executor.wake_ns` sends it.  There a close is never given up while the account holds
  the position: a refusal is tried again 1, 2, 4, ... up to 60 seconds later (noted as an
  error at the fifth in a row), and an unconfirmed cancel is asked again the same way.  An exit
  order the venue refuses or cancels goes again at the next trading day's first session (after
  the same pauses on a venue that trades around the clock), one the kill switch cancelled once
  it is re-armed.  A day order that expires (a broker of day orders only) goes again, for its
  rest, when the session takes it, after a pause when it expired while its session still takes
  orders: a take profit, a limit entry, DCA and grid levels; any other expiry ends an order
  like a refusal.  Grid take profits wait and back off like exits.  New entries wait while the
  kill switch is armed.  There an executor ends only once the venue confirmed the end of every
  order it cancelled (an order may fill until then) and closes what such a fill bought; a fill
  that reaches an ended executor takes it up again to close it, as an error.  It refuses to
  start beside a running executor of the other side of a symbol the account nets, and ends,
  with a warning, when the account no longer holds its side.  The bar engine and the simulated
  venue keep such exits, so their orders do not change.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from enum import StrEnum
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol

from vietquant.backtest.orders import (
    CondState,
    init_trail,
    price_hit,
    stop_hit,
    stop_level,
    touch_hit,
    trail_tick,
    update_trail,
)
from vietquant.backtest.strategy import Context, Strategy
from vietquant.core.domain import (
    NS_PER_SECOND,
    Bar,
    Fill,
    Instrument,
    Order,
    OrderType,
    Side,
    Trail,
    TrailKind,
    from_ns,
    to_ns,
)
from vietquant.markets.base import MarketRules, board_quantity
from vietquant.tables import Table

if TYPE_CHECKING:
    from vietquant.runtime.risk import ExitRoom

_ZERO = Decimal(0)
_ONE = Decimal(1)
_BPS = Decimal(10_000)
_LONG_SHORT = {Side.BUY: "long", Side.SELL: "short"}

Handle = Any  # an order handle: an int on the bar engine, a client order id on the runtime


class Status(StrEnum):
    """Hummingbot's runnable states."""

    NOT_STARTED = "not_started"
    RUNNING = "running"
    SHUTTING_DOWN = "shutting_down"
    TERMINATED = "terminated"


class CloseType(StrEnum):
    """Why an executor ended; ``EARLY_STOP`` is a controller-requested stop."""

    TAKE_PROFIT = "take_profit"
    STOP_LOSS = "stop_loss"
    TRAILING_STOP = "trailing_stop"
    TIME_LIMIT = "time_limit"
    MAX_LOSS = "max_loss"
    EARLY_STOP = "early_stop"
    ENTRY_TIMEOUT = "entry_timeout"
    COMPLETED = "completed"
    FAILED = "failed"


class LevelState(StrEnum):
    """Grid level life cycle (Hummingbot)."""

    NOT_ACTIVE = "not_active"
    OPEN_ORDER_PLACED = "open_order_placed"
    OPEN_ORDER_FILLED = "open_order_filled"
    CLOSE_ORDER_PLACED = "close_order_placed"
    COMPLETE = "complete"


class ExecFill(NamedTuple):
    """One execution of an executor's order."""

    symbol: str
    side: Side
    quantity: Decimal
    price: Decimal
    fee: Decimal
    ts_ns: int
    #: The part of ``quantity`` the venue kept as its fee (a spot exchange charging the coin
    #: bought): the executor holds that much less.
    fee_quantity: Decimal = Decimal(0)


# --------------------------------------------------------------------------- validation


def _dec(value: object, name: str) -> Decimal:
    if isinstance(value, bool) or isinstance(value, float):
        raise TypeError(f"{name} must be a Decimal, int or numeric string, not a float or bool")
    try:
        out = value if isinstance(value, Decimal) else Decimal(str(value))
    except Exception:
        raise ValueError(f"{name} must be numeric, got {value!r}") from None
    if not out.is_finite():
        raise ValueError(f"{name} must be finite")
    return out


def _opt_dec(value: object, name: str) -> Decimal | None:
    return None if value is None else _dec(value, name)


def _side(value: Side | str) -> Side:
    if isinstance(value, Side):
        return value
    text = str(value).lower()
    if text in ("buy", "long"):
        return Side.BUY
    if text in ("sell", "short"):
        return Side.SELL
    raise ValueError(f"side must be 'buy'/'long' or 'sell'/'short', got {value!r}")


def _pos_int(value: object, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _setf(obj: object, name: str, value: object) -> None:
    object.__setattr__(obj, name, value)


# --------------------------------------------------------------------------- configs


@dataclass(frozen=True, slots=True)
class Barriers:
    """The exits of a position (Hummingbot's triple barrier plus trailing stop).

    ``stop_loss`` / ``take_profit`` are fractions of the anchor price (entry fill price for a
    position executor, average price for DCA); ``max_loss`` is an absolute loss in quote currency
    for the whole position, turned into a stop at ``avg -/+ max_loss / (quantity * multiplier)``.
    ``trailing_delta`` is the trail as a fraction of the running extreme and ``trailing_activation``
    the profit fraction at which trailing starts (default: from the start).  ``time_limit`` is a
    number of bars or a ``timedelta`` (wall clock, checked on every update, exits by market).

    Order types: ``stop_loss_order`` ``"stop"`` (market once triggered) or ``"stop_limit"`` (a limit
    ``stop_limit_offset`` of the trigger away); ``take_profit_order`` ``"limit"`` (resting limit)
    or ``"market"`` (market-if-touched); ``time_limit_order`` ``"close"`` (an at-close order on the
    last bar of the holding period, the triple-barrier label's vertical exit; needs
    ``time_limit >= 2`` bars) or ``"open"`` (a market order at the next open).
    """

    stop_loss: Decimal | None = None
    take_profit: Decimal | None = None
    time_limit: int | timedelta | None = None
    trailing_activation: Decimal | None = None
    trailing_delta: Decimal | None = None
    max_loss: Decimal | None = None
    stop_loss_order: str = "stop"
    stop_limit_offset: Decimal = Decimal("0.001")
    take_profit_order: str = "limit"
    time_limit_order: str = "close"

    def __post_init__(self) -> None:
        sl = _opt_dec(self.stop_loss, "stop_loss")
        tp = _opt_dec(self.take_profit, "take_profit")
        act = _opt_dec(self.trailing_activation, "trailing_activation")
        delta = _opt_dec(self.trailing_delta, "trailing_delta")
        loss = _opt_dec(self.max_loss, "max_loss")
        off = _dec(self.stop_limit_offset, "stop_limit_offset")
        if sl is not None and not _ZERO < sl < _ONE:
            raise ValueError("stop_loss must be a fraction in (0, 1)")
        if tp is not None and not tp > 0:
            raise ValueError("take_profit must be positive")
        if delta is not None and not _ZERO < delta < _ONE:
            raise ValueError("trailing_delta must be a fraction in (0, 1)")
        if act is not None and (delta is None or not act > 0):
            raise ValueError("trailing_activation needs a positive value and a trailing_delta")
        if loss is not None and not loss > 0:
            raise ValueError("max_loss must be positive")
        if not _ZERO <= off < _ONE:
            raise ValueError("stop_limit_offset must be in [0, 1)")
        if self.stop_loss_order not in ("stop", "stop_limit"):
            raise ValueError("stop_loss_order must be 'stop' or 'stop_limit'")
        if self.take_profit_order not in ("limit", "market"):
            raise ValueError("take_profit_order must be 'limit' or 'market'")
        if self.time_limit_order not in ("close", "open"):
            raise ValueError("time_limit_order must be 'close' or 'open'")
        limit = self.time_limit
        if limit is not None:
            if isinstance(limit, timedelta):
                if limit <= timedelta(0):
                    raise ValueError("time_limit must be positive")
            else:
                _pos_int(limit, "time_limit")
                if self.time_limit_order == "close" and limit < 2:
                    raise ValueError(
                        "time_limit_order='close' needs time_limit >= 2 bars (an at-close order "
                        "created on a bar trades at the close of the next one); use 'open'"
                    )
        for name, value in (
            ("stop_loss", sl),
            ("take_profit", tp),
            ("trailing_activation", act),
            ("trailing_delta", delta),
            ("max_loss", loss),
            ("stop_limit_offset", off),
        ):
            _setf(self, name, value)

    @property
    def any(self) -> bool:
        return any(
            v is not None
            for v in (self.stop_loss, self.take_profit, self.time_limit, self.trailing_delta,
                      self.max_loss)
        )  # fmt: skip


def _barriers(value: Barriers | Mapping[str, Any] | None) -> Barriers:
    if value is None:
        return Barriers()
    if isinstance(value, Barriers):
        return value
    data = dict(value)
    trailing = data.pop("trailing", None)
    if trailing is not None:
        data.setdefault("trailing_activation", trailing.get("activation"))
        data.setdefault("trailing_delta", trailing.get("delta"))
    return Barriers(**data)


@dataclass(frozen=True, slots=True)
class PositionConfig:
    """A single entry with a triple barrier.

    ``entry`` is ``"market"``, ``"limit"`` (at ``entry_price``, or ``entry_offset`` of the last
    price below it for a buy / above for a sell) or ``"limit_maker"`` (post-only).  An unfilled
    entry is cancelled after ``entry_timeout`` bars (the executor ends ``ENTRY_TIMEOUT`` if
    nothing filled)."""

    symbol: str
    side: Side | str
    quantity: Decimal
    entry: str = "market"
    entry_price: Decimal | None = None
    entry_offset: Decimal | None = None
    entry_timeout: int | None = None
    barriers: Barriers | Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not self.symbol:
            raise ValueError("symbol is required")
        _setf(self, "side", _side(self.side))
        qty = _dec(self.quantity, "quantity")
        if not qty > 0:
            raise ValueError("quantity must be positive")
        _setf(self, "quantity", qty)
        if self.entry not in ("market", "limit", "limit_maker"):
            raise ValueError("entry must be 'market', 'limit' or 'limit_maker'")
        price = _opt_dec(self.entry_price, "entry_price")
        offset = _opt_dec(self.entry_offset, "entry_offset")
        if self.entry == "market" and (price is not None or offset is not None):
            raise ValueError("a market entry takes no entry_price / entry_offset")
        if self.entry != "market" and (price is None) == (offset is None):
            raise ValueError("a limit entry needs exactly one of entry_price, entry_offset")
        if price is not None and not price > 0:
            raise ValueError("entry_price must be positive")
        if offset is not None and not _ZERO <= offset < _ONE:
            raise ValueError("entry_offset must be a fraction in [0, 1)")
        _setf(self, "entry_price", price)
        _setf(self, "entry_offset", offset)
        if self.entry_timeout is not None:
            _pos_int(self.entry_timeout, "entry_timeout")
        _setf(self, "barriers", _barriers(self.barriers))


@dataclass(frozen=True, slots=True)
class DcaLevel:
    """One rung of a DCA ladder: an absolute ``price`` or an ``offset`` (fraction of the reference
    price, below it for a buy ladder) and an ``amount`` (shares, or quote currency when the
    config's ``amount_unit`` is ``"quote"``)."""

    amount: Decimal
    price: Decimal | None = None
    offset: Decimal | None = None

    def __post_init__(self) -> None:
        _setf(self, "amount", _dec(self.amount, "amount"))
        if not self.amount > 0:
            raise ValueError("a DCA level amount must be positive")
        price = _opt_dec(self.price, "price")
        offset = _opt_dec(self.offset, "offset")
        if (price is None) == (offset is None):
            raise ValueError("a DCA level needs exactly one of price, offset")
        if price is not None and not price > 0:
            raise ValueError("a DCA level price must be positive")
        if offset is not None and not _ZERO <= offset < _ONE:
            raise ValueError("a DCA level offset must be a fraction in [0, 1)")
        _setf(self, "price", price)
        _setf(self, "offset", offset)


@dataclass(frozen=True, slots=True)
class DcaConfig:
    """Scale into a position over ``levels``; exits hang off the average price.

    ``mode="maker"`` rests a limit order per level (placed only while the price is within
    ``activation_bounds`` of the level, a fraction, if given); ``mode="taker"`` sends a market
    order when the last price crosses a level (a buy ladder: ``price <= level``).  ``barriers``
    are anchored at the **average price** of the filled levels and re-priced after each fill;
    ``barriers.time_limit`` counts from the first fill."""

    symbol: str
    side: Side | str
    levels: Sequence[DcaLevel]
    mode: str = "maker"
    amount_unit: str = "quantity"
    activation_bounds: Decimal | None = None
    reference_price: Decimal | None = None
    barriers: Barriers | Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not self.symbol:
            raise ValueError("symbol is required")
        _setf(self, "side", _side(self.side))
        levels = tuple(self.levels)
        if not levels or not all(isinstance(level, DcaLevel) for level in levels):
            raise ValueError("levels must be a non-empty sequence of DcaLevel")
        _setf(self, "levels", levels)
        if self.mode not in ("maker", "taker"):
            raise ValueError("mode must be 'maker' or 'taker'")
        if self.amount_unit not in ("quantity", "quote"):
            raise ValueError("amount_unit must be 'quantity' or 'quote'")
        bounds = _opt_dec(self.activation_bounds, "activation_bounds")
        if bounds is not None and not bounds > 0:
            raise ValueError("activation_bounds must be positive")
        _setf(self, "activation_bounds", bounds)
        ref = _opt_dec(self.reference_price, "reference_price")
        if ref is not None and not ref > 0:
            raise ValueError("reference_price must be positive")
        _setf(self, "reference_price", ref)
        _setf(self, "barriers", _barriers(self.barriers))


@dataclass(frozen=True, slots=True)
class GridConfig:
    """A range grid.

    ``levels`` prices are spread evenly from ``start_price`` to ``end_price`` (or as many as fit
    with ``min_spread``, a fraction of the price, between neighbours) and snapped to the tick
    ladder.  A buy grid rests a buy limit per level below the last price; each filled level gets
    a take-profit limit at ``take_profit`` (a fraction of the level price; default the next level
    up) and cycles again after it fills (``recycle``).  ``quantity_per_level`` or ``total_amount``
    (split over the levels, in shares or quote currency by ``amount_unit``) sizes each level.
    ``max_open_orders`` bounds the entry orders resting at once (nearest first) and
    ``activation_bounds`` (fraction of the last price) keeps orders away from far levels.
    ``stop_price`` closes everything at market when a bar closes through it (a buy grid: at or
    below) and ``time_limit`` (bars from the start) does the same."""

    symbol: str
    side: Side | str
    start_price: Decimal
    end_price: Decimal
    levels: int | None = None
    min_spread: Decimal | None = None
    quantity_per_level: Decimal | None = None
    total_amount: Decimal | None = None
    amount_unit: str = "quantity"
    take_profit: Decimal | None = None
    max_open_orders: int = 5
    activation_bounds: Decimal | None = None
    stop_price: Decimal | None = None
    time_limit: int | None = None
    recycle: bool = True
    post_only: bool = False

    def __post_init__(self) -> None:
        if not self.symbol:
            raise ValueError("symbol is required")
        _setf(self, "side", _side(self.side))
        start = _dec(self.start_price, "start_price")
        end = _dec(self.end_price, "end_price")
        if not 0 < start < end:
            raise ValueError("need 0 < start_price < end_price")
        _setf(self, "start_price", start)
        _setf(self, "end_price", end)
        if (self.levels is None) == (self.min_spread is None):
            raise ValueError("give exactly one of levels, min_spread")
        if self.levels is not None:
            _pos_int(self.levels, "levels", 2)
        spread = _opt_dec(self.min_spread, "min_spread")
        if spread is not None and not spread > 0:
            raise ValueError("min_spread must be positive")
        _setf(self, "min_spread", spread)
        per = _opt_dec(self.quantity_per_level, "quantity_per_level")
        total = _opt_dec(self.total_amount, "total_amount")
        if (per is None) == (total is None):
            raise ValueError("give exactly one of quantity_per_level, total_amount")
        for name, value in (("quantity_per_level", per), ("total_amount", total)):
            if value is not None and not value > 0:
                raise ValueError(f"{name} must be positive")
        _setf(self, "quantity_per_level", per)
        _setf(self, "total_amount", total)
        if self.amount_unit not in ("quantity", "quote"):
            raise ValueError("amount_unit must be 'quantity' or 'quote'")
        tp = _opt_dec(self.take_profit, "take_profit")
        if tp is not None and not tp > 0:
            raise ValueError("take_profit must be positive")
        _setf(self, "take_profit", tp)
        _pos_int(self.max_open_orders, "max_open_orders")
        bounds = _opt_dec(self.activation_bounds, "activation_bounds")
        if bounds is not None and not bounds > 0:
            raise ValueError("activation_bounds must be positive")
        _setf(self, "activation_bounds", bounds)
        stop = _opt_dec(self.stop_price, "stop_price")
        if stop is not None and not stop > 0:
            raise ValueError("stop_price must be positive")
        _setf(self, "stop_price", stop)
        if self.time_limit is not None:
            _pos_int(self.time_limit, "time_limit")


# --------------------------------------------------------------------------- the port


class ExecutorPort(Protocol):
    """What an executor needs from an engine.  Implemented by :class:`ContextPort` (bar engine) and
    :class:`vietquant.runtime.executors.RuntimePort` (runtime).  ``kind`` is one of ``"market"``,
    ``"limit"``, ``"stop"``, ``"stop_limit"``, ``"mit"``, ``"trailing_stop"``, ``"atc"``;
    ``submit`` returns a handle or ``None`` when nothing was sent (``last_error`` says why)."""

    last_error: str

    @property
    def ts_ns(self) -> int:
        """The engine's current time; read-only, so a property on an engine satisfies it."""
        ...

    def price(self, symbol: str) -> Decimal | None: ...

    def is_fresh(self, symbol: str) -> bool:
        """True when ``symbol`` has a new bar in the current step."""
        ...

    def position(self, symbol: str) -> Decimal: ...

    def multiplier(self, symbol: str) -> Decimal: ...

    def rules(self, symbol: str) -> MarketRules | None: ...

    def round_price(self, symbol: str, price: Decimal, side: Side) -> Decimal: ...

    def round_quantity(self, symbol: str, quantity: Decimal) -> Decimal: ...

    def submit(
        self,
        symbol: str,
        side: Side,
        quantity: Decimal,
        kind: str,
        *,
        limit: Decimal | None = None,
        trigger: Decimal | None = None,
        trail: Trail | None = None,
        reduce_only: bool = False,
        post_only: bool = False,
        tif: str = "gtc",
        tag: str = "",
    ) -> Handle | None: ...

    def cancel(self, handle: Handle) -> None: ...

    def modify(
        self,
        handle: Handle,
        *,
        price: Decimal | None = None,
        quantity: Decimal | None = None,
        trigger: Decimal | None = None,
    ) -> bool: ...

    def link(self, kind: str, handles: Sequence[Handle]) -> None: ...

    def is_open(self, handle: Handle) -> bool: ...

    def enforces_reduce_only(self, symbol: str) -> bool:
        """Whether the venue of ``symbol`` refuses to let a reduce-only order grow or flip the
        position.  Where it does not, a close waits until the executor's other orders are gone."""
        ...

    def holds_conditional(self, symbol: str, kind: str) -> bool:
        """Whether the venue of ``symbol`` keeps a ``kind`` order (``"stop"``, ``"stop_limit"``,
        ``"mit"``, ``"trailing_stop"``) until it triggers, natively or by emulation.  Where it
        does not, the executor watches that exit level itself."""
        ...

    def bar(self, symbol: str) -> Bar | None:
        """The newest completed bar of ``symbol`` (``None`` before the first), stamped with the
        time it closed."""
        ...

    def tick(
        self, symbol: str, since_ns: int
    ) -> tuple[Decimal | None, Decimal | None, int, bool] | None:
        """What a watched level of ``symbol`` is judged at on a tick: ``(bid, ask, made_ns,
        trade)`` of the newest market data (by exchange time, then arrival) that was made and
        received after ``since_ns``, a trade as ``(price, price, made_ns, True)``.  A side the
        book lacks is ``None``; a trade at no positive price and a crossed quote are not market
        data.  ``None`` without such data."""
        ...

    def continuous(self, symbol: str, ts_ns: int) -> bool:
        """Whether the order book of ``symbol`` matches orders as they come at ``ts_ns`` by the
        venue's calendar (:meth:`~vietquant.markets.base.TradingCalendar.book_matches_at`; a
        venue without phases always does)."""
        ...

    def band(self, symbol: str) -> tuple[Decimal | None, Decimal | None]:
        """Today's ``(floor, ceiling)`` of ``symbol`` (``None`` for an end not known)."""
        ...

    def last_trade(self, symbol: str, since_ns: int) -> Decimal | None:
        """The price of the last trade of ``symbol`` if it was made after ``since_ns`` (at that
        exchange time only when it arrived later), else ``None``; always ``None`` in the bar
        engine."""
        ...

    def exit_room(
        self,
        symbol: str,
        side: Side,
        quantity: Decimal,
        kind: str,
        replacing: Handle | None = None,
        price: Decimal | None = None,
    ) -> ExitRoom | None:
        """How much of an exit (``quantity`` of a ``kind`` order to ``side`` that closes the
        position) can go out now in one order and why not all of it; ``None`` where the venue
        keeps an exit it cannot fill yet (the bar engine, a simulated venue).  ``replacing`` is
        the working exit being resized, ``price`` its limit, else its trigger (``None`` for a
        market exit).  A pure check: nothing is counted or sent."""
        ...

    def is_day_order(self, handle: Handle) -> bool:
        """Whether the order ``handle`` went out as a day order (it expires at the close)."""
        ...

    def nets(self, symbol: str) -> bool:
        """Whether the account holds one net position of ``symbol`` (a long and a short of it
        cancel out), rather than a long and a short leg."""
        ...

    def opens_at(self, symbol: str, kind: str, price: Decimal | None = None) -> int | None:
        """When (ns) the venue next takes a ``kind`` order for ``symbol`` (at ``price``, which
        must be inside the day's price band), if it takes none now; ``None`` when it takes one
        now or keeps an order until it can work it (the bar engine, a simulated venue).  A pure
        check."""
        ...


# --------------------------------------------------------------------------- executor base

_ROLE_CLOSE = {
    "stop": CloseType.STOP_LOSS,
    "take_profit": CloseType.TAKE_PROFIT,
    "trail": CloseType.TRAILING_STOP,
    "time_limit": CloseType.TIME_LIMIT,
    "max_loss": CloseType.MAX_LOSS,
}
_EXIT_ROLES = ("take_profit", "stop", "trail", "max_loss")
_MAX_CLOSE_TRIES = 5
# A close held up on a tick-fed runtime (an unconfirmed cancel, a refused close) is tried again
# at most this often; on bars it is tried at each bar.
_RETRY_GAP_NS = NS_PER_SECOND
# Exit order kinds a venue may not keep; the executor then watches their level itself.
_CONDITIONAL_KINDS = {
    "stop": OrderType.STOP,
    "stop_limit": OrderType.STOP_LIMIT,
    "mit": OrderType.MIT,
    "trailing_stop": OrderType.TRAILING_STOP,
}
# Watched levels are checked in this order, so a bar that reaches both a stop and a take profit
# closes as a stop (the bar engine's pessimistic intrabar rule).
_WATCH_ORDER = ("stop", "max_loss", "trail", "take_profit")
# On a venue that refuses what it cannot fill yet, a refused close or an unconfirmed cancel is
# tried again after 1, 2, 4, ... seconds, at most this far apart, and a wait whose end is not
# known is checked this often.
_MAX_GAP_NS = 60 * NS_PER_SECOND


def _gap_ns(tries: int) -> int:
    """The wait after the ``tries``-th refusal in a row (1 s, 2 s, 4 s, ... up to 60 s)."""
    return min(NS_PER_SECOND << min(tries - 1, 6), _MAX_GAP_NS)


# A watched level is judged at the mid of a quote only when its ask is at most this many times
# its bid; a wider quote (or a one-sided one) says only where one side of the book is.
_NARROW = Decimal("1.1")
# A position whose levels are watched and for which no usable price came for this long, while
# its venue's session takes orders, is logged once as a warning.
_BLIND_NS = 300 * NS_PER_SECOND


def _next_session_ns(rules: MarketRules | None, now_ns: int) -> int | None:
    """When the first session of the venue's next trading day after ``now_ns`` starts; ``None``
    for a venue that trades around the clock (no regular sessions) or without rules."""
    if rules is None or not rules.calendar.regular:
        return None
    calendar = rules.calendar
    day = calendar.next_trading_day(from_ns(now_ns).astimezone(calendar.tz).date())
    first = calendar.sessions(day)[0].start
    return to_ns(datetime.combine(day, first, tzinfo=calendar.tz))


class _Watch:
    """An exit the executor watches itself because the venue cannot keep its order: ``order``
    is the order the venue would have held (side, trigger or trail), ``state`` its trailing
    state and ``set_ns`` the time when the level was set.  Only market data made and received
    after ``set_ns`` counts: the first bar that closes after it at its close only (its high and
    low may predate the level), later bars at their high and low (``opened``: that first bar
    was seen)."""

    __slots__ = ("opened", "order", "set_ns", "state")

    def __init__(self, order: Order, set_ns: int) -> None:
        self.order = order
        self.set_ns = set_ns
        self.state = CondState()
        self.opened = False


class _Ladder:
    """The price rounding of an ``Instrument``, taken from a port: all the trailing-stop
    arithmetic of :mod:`vietquant.backtest.orders` uses for an executor's trail, which is in
    basis points."""

    __slots__ = ("port", "symbol")

    def __init__(self, port: ExecutorPort, symbol: str) -> None:
        self.port = port
        self.symbol = symbol

    def round_price(self, price: Decimal, side: Side) -> Decimal:
        return self.port.round_price(self.symbol, price, side)


class Executor:
    """Base class: bookkeeping, exit legs, shutdown.  Subclasses implement ``_start`` and
    ``_update`` and react to fills in ``_filled`` and to orders ending in ``_order_closed``."""

    kind = "executor"
    #: Whether the executor closes the position it opened itself.  On an account that nets a
    #: symbol such an executor needs the account to hold its side: it does not start against the
    #: other side and ends once its own is gone.
    closes = True

    def __init__(self, config: Any, executor_id: str = "", controller_id: str = "") -> None:
        self.config = config
        self.id = executor_id
        self.controller_id = controller_id
        self.symbol: str = config.symbol
        self.side: Side = config.side
        self.exit_side = Side.SELL if self.side is Side.BUY else Side.BUY
        self.status = Status.NOT_STARTED
        self.close_type: CloseType | None = None
        self.reason = ""
        self.warnings: list[str] = []
        self.orders: dict[Handle, str] = {}
        self.fills: list[tuple[str, ExecFill]] = []
        self.held = _ZERO  # quantity in the executor's direction
        self.avg_entry = _ZERO
        self.avg_exit = _ZERO
        self.exited = _ZERO
        self.realized = _ZERO  # gross realised PnL (quote currency)
        self.fees = _ZERO
        self.opened_ts: int | None = None
        self.closed_ts: int | None = None
        self.settlement_blocked_until: date | None = None
        #: Venue-local time on ``settlement_blocked_until`` from which the shares are sellable
        #: (``None``: the whole date), as the venue's release policy fixes it.
        self.settlement_release_at: time | None = None
        self.bars = 0  # new bars of the symbol seen since start
        self._live: set[Handle] = set()
        self._filled_handles: set[Handle] = set()
        self._handle_qty: dict[Handle, Decimal] = {}
        self._leg: dict[str, Handle] = {}
        self._leg_state: dict[str, tuple[Decimal | None, Decimal | None, Decimal]] = {}
        self._fill_bar: int | None = None
        self._time_armed = False
        self._time_fallback = False
        self._closing_type: CloseType | None = None
        self._close_tries = 0
        # cancelled orders whose end the venue has not confirmed yet: on a venue that refuses
        # what it cannot fill yet every one (the executor ends only once they have), elsewhere
        # those a close waits for (a venue that does not enforce reduce-only)
        self._cancelling: set[Handle] = set()
        self._cancel_checks = 0
        self._last_try_ns = 0
        self._multiplier = _ONE
        # exit levels watched here, by role, because the venue cannot keep their orders
        self._watched: dict[str, _Watch] = {}
        # resized exit orders cancelled because the venue cannot amend them: their replacement
        # goes out once the cancel is confirmed (only on a venue that does not enforce
        # reduce-only, which would count both together)
        self._replacing: set[Handle] = set()
        self._exit_anchor: Decimal | None = None
        #: When the host should call :meth:`wake` (``None``: no alarm).  Set on a venue that
        #: refuses what it cannot fill yet (:meth:`ExecutorPort.exit_room`), and by a TWAP.
        self.wake_ns: int | None = None
        #: ``(level, message)`` the host logs and empties: a close that waits or keeps being
        #: refused on such a venue.
        self.notes: list[tuple[str, str]] = []
        # the venue refuses what it cannot fill yet (``exit_room`` is not ``None``: a broker):
        # retries go by the host's alarm and a close is never given up
        self._broker = False
        self._waited = ""  # the wait last reported
        self._waited_ns = 0  # when the close started to wait (the first wait reported)
        self._blocked = False  # the wait last reported says the close cannot be sent
        #: what a held-back market close tells the user (the host logs and pushes each once):
        #: ``(level, message, state, reason)``, state ``waiting``, ``gone`` or ``blocked``
        self.exit_waits: list[tuple[str, str, str, str]] = []
        # an order that ended without filling and goes again (an exit leg, a DCA or grid level,
        # a limit entry), by key: (its ends in a row, the time before which it does not go)
        self._retry: dict[str, tuple[int, int]] = {}
        self._leg_ns: dict[str, int] = {}  # when each exit leg working at a broker was sent
        self._ticked = False  # ticks (trades, quotes, books) of the symbol reach the executor
        self._priced_ns = 0  # when a watched level last had a usable price
        self._blind = False  # the lack of a usable price is logged

    # -- public state ---------------------------------------------------------------------

    @property
    def is_active(self) -> bool:
        return self.status in (Status.RUNNING, Status.SHUTTING_DOWN)

    @property
    def is_done(self) -> bool:
        return self.status is Status.TERMINATED

    @property
    def direction(self) -> int:
        return 1 if self.side is Side.BUY else -1

    @property
    def net_pnl(self) -> Decimal:
        """Realised PnL net of fees (the unrealised part of an open position is not included)."""
        return self.realized - self.fees

    def unrealized(self, price: Decimal | None) -> Decimal:
        if price is None or self.held == 0:
            return _ZERO
        return (price - self.avg_entry) * self.held * self.direction * self._multiplier

    @property
    def volume(self) -> Decimal:
        """Quote-currency value traded so far."""
        return sum((f.quantity * f.price for _, f in self.fills), _ZERO) * self._multiplier

    @property
    def cost_basis(self) -> Decimal:
        entered = sum((f.quantity * f.price for _, f in self.fills if f.side is self.side), _ZERO)
        return entered * self._multiplier

    def row(self, price: Decimal | None = None) -> dict[str, object]:
        """One report row (see :func:`executor_report`)."""
        entered = sum((f.quantity for _, f in self.fills if f.side is self.side), _ZERO)
        basis = self.cost_basis
        net = self.net_pnl
        return {
            "id": self.id,
            "controller": self.controller_id,
            "kind": self.kind,
            "symbol": self.symbol,
            "side": _LONG_SHORT[self.side],
            "status": self.status.value,
            "close_type": None if self.close_type is None else self.close_type.value,
            "reason": self.reason,
            "quantity": entered,
            "avg_entry": self.avg_entry if self.held or self.exited else None,
            "avg_exit": self.avg_exit if self.exited else None,
            "realized_pnl": self.realized,
            "fees": self.fees,
            "net_pnl": net,
            "unrealized_pnl": self.unrealized(price),
            "return": float(net / basis) if basis else None,
            "bars": self.bars,
            "opened_ts": None if self.opened_ts is None else from_ns(self.opened_ts),
            "closed_ts": None if self.closed_ts is None else from_ns(self.closed_ts),
            "settlement_blocked_until": self.settlement_blocked_until,
            "warnings": "; ".join(self.warnings),
        }

    # -- lifecycle (called by the orchestrator) --------------------------------------------

    def start(self, port: ExecutorPort, running: Sequence[Executor] = ()) -> None:
        """Start: refuse with the reason (``FAILED``) what cannot run here, else send the first
        orders.  ``running`` are the other executors of the same host."""
        if self.status is not Status.NOT_STARTED:
            raise RuntimeError(f"executor {self.id} already started")
        self.status = Status.RUNNING
        rules = port.rules(self.symbol)
        self._multiplier = port.multiplier(self.symbol)
        self._broker = port.exit_room(self.symbol, self.exit_side, _ZERO, "limit") is not None
        opposed = self._opposed(port, running)
        if opposed:
            self._note("warning", f"executor {self.id} not started: {opposed}")
        reason = self._reject_reason(port, rules) or opposed
        if reason:
            self._fail(port, reason)
            return
        self._start(port)

    def _trades(self) -> tuple[tuple[str, Side], ...]:
        """``(symbol, side)`` of every position its entries (for an arbitrage or XEMM, both
        legs) build in the account."""
        return ((self.symbol, self.side),)

    def _opposed(self, port: ExecutorPort, running: Sequence[Executor]) -> str | None:
        """Why the executor cannot run beside ``running`` or beside what the account holds, on a
        venue that refuses what it cannot fill yet: the account nets a symbol that one of them
        holds on the other side and closes itself, so that its exits would trade the position
        of the other."""
        if not self._broker:
            return None
        for other in running:
            if not other.is_active or not (self.closes or other.closes):
                continue
            for symbol, side in self._trades():
                theirs = next((s for name, s in other._trades() if name == symbol), side)
                if theirs is not side and port.nets(symbol):
                    return (
                        f"executor {other.id} is {_LONG_SHORT[theirs]} {symbol} and the account "
                        f"holds one net position of it: a {_LONG_SHORT[side]} executor beside it "
                        "would trade its position"
                    )
        held = port.position(self.symbol)
        if self.closes and held * self.direction < 0 and port.nets(self.symbol):
            return (
                f"the account holds {held} {self.symbol} as one net position: a "
                f"{_LONG_SHORT[self.side]} executor would only reduce it and could not exit"
            )
        return None

    def update(self, port: ExecutorPort, *, tick: bool = False) -> None:
        """Called after every new bar of an engine step (``tick=False``) or on a tick event."""
        if self.status is Status.TERMINATED or self.status is Status.NOT_STARTED:
            return
        if not tick:
            self._scan_closed(port)
        if self.status is Status.TERMINATED:
            return
        if port.is_fresh(self.symbol):
            if tick:
                self._ticked = True
            else:
                self.bars += 1
        if self.status is Status.RUNNING:
            if self._broker and self.closes and self.held > 0 and self._ledger_gone(port):
                return
            if self._watched:
                self._check_watched(port, tick)
            if self.status is Status.RUNNING:
                self._update(port)
            if self._broker and self.status is Status.RUNNING:
                self._check_blind(port)
        elif (
            self.status is Status.SHUTTING_DOWN
            and not self._broker
            and (not tick or port.ts_ns - self._last_try_ns >= _RETRY_GAP_NS)
        ):
            if self._cancelling:
                self._chase_cancels(port)
            if self.status is Status.SHUTTING_DOWN:
                self._wind_down(port)

    def wake(self, port: ExecutorPort) -> None:
        """The host's alarm for :attr:`wake_ns` went off: send what waited for its shares, its
        session or its retry, ask again for an unconfirmed cancel, or try the close again."""
        self.wake_ns = None
        if self.status is Status.RUNNING:
            if self._cancelling:
                self._chase_cancels(port)
            self._resume(port)
            if self.status is Status.RUNNING:
                self._check_blind(port)
        elif self.status is Status.SHUTTING_DOWN:
            if self._cancelling:
                self._chase_cancels(port)
            if self.status is Status.SHUTTING_DOWN:
                self._wind_down(port)

    def on_fill(self, port: ExecutorPort, handle: Handle, fill: ExecFill) -> bool:
        role = self.orders.get(handle)
        if role is None:
            return False
        entering = fill.side is self.side
        if entering and self.status is Status.TERMINATED and self._broker:
            self._reopen(port, role, fill)
        self._filled_handles.add(handle)
        self._handle_qty[handle] = self._handle_qty.get(handle, _ZERO) + fill.quantity
        self.fills.append((role, fill))
        self.fees += fill.fee
        if entering:
            bought = fill.quantity - fill.fee_quantity
            total = self.held + bought
            self.avg_entry = (self.avg_entry * self.held + fill.price * bought) / total
            self.held = total
            if self.opened_ts is None:
                self.opened_ts = fill.ts_ns
                self._fill_bar = self.bars + 1
                self._settlement(port, fill)
        else:
            if role == "close":
                self._retry.pop("close", None)
            closed = min(self.held, fill.quantity)
            self.realized += (
                (fill.price - self.avg_entry) * closed * self.direction * self._multiplier
            )
            done = self.exited + closed
            if done > 0:  # an exit before any entry (an arbitrage's sell leg) closes nothing
                self.avg_exit = (self.avg_exit * self.exited + fill.price * closed) / done
            self.exited = done
            self.held -= closed
        self._filled(port, role, handle, fill, entering)
        if entering and self.status is Status.SHUTTING_DOWN and self._broker:
            self._wind_down(port)  # what an entry filled while the executor stops goes too
        return True

    def _reopen(self, port: ExecutorPort, role: str, fill: ExecFill) -> None:
        """An entry filled after the executor ended (the venue reported it after the order's
        end): take the executor up again to close that fill, so that no position is left
        without an owner, and log it as an error."""
        ended = self.close_type.value if self.close_type is not None else "ended"
        self._note(
            "error",
            f"executor {self.id} had ended ({ended}) when {fill.quantity} {fill.symbol} filled on "
            f"its {role} order; it closes them",
        )
        self.status = Status.SHUTTING_DOWN
        self._closing_type = self.close_type
        self.close_type = None
        self.closed_ts = None
        self._retry.pop("close", None)
        self._waited = ""

    def on_order(
        self,
        port: ExecutorPort,
        handle: Handle,
        state: str,
        reason: str = "",
        *,
        as_asked: bool = False,
    ) -> None:
        """An order left the book: ``state`` is ``"filled"``, ``"rejected"``, ``"canceled"``,
        ``"expired"`` or ``"closed"`` (the engine only tells that it is gone).  ``as_asked``:
        the venue ended it as the order's own terms asked (a post-only order that would have
        taken liquidity, an immediate-or-cancel order that found nothing, self-trade
        prevention), not as a refusal."""
        if handle in self._cancelling or handle in self._replacing:  # a cancel of ours ended
            self._cancelling.discard(handle)
            if handle in self._replacing:  # a resized exit waits for it: send that exit now
                self._replacing.discard(handle)
                if self.status is Status.RUNNING and self._exit_anchor is not None:
                    self._sync_exits(port, self._exit_anchor)
            elif not self._cancelling and self.status is Status.SHUTTING_DOWN:
                self._wind_down(port)  # the close, or the end, waited for every cancel
            return
        role = self.orders.get(handle)
        if role is None or handle not in self._live:
            return
        self._live.discard(handle)
        again = self._day_order_ended(port, handle, state)
        killed = self._kill_cancelled(port, state)
        if state != "filled" and (again or handle not in self._filled_handles):
            text = f"{role} order {state}" + (f": {reason}" if reason else "")
            sibling = state == "canceled" and "sibling" in reason
            if not again and not sibling and (state != "canceled" or self.status is Status.RUNNING):
                self.warnings.append(text)
            self._order_closed(port, role, handle, state, reason, as_asked=as_asked)
            if (
                role == "time_limit"
                and state != "canceled"
                and not self._time_fallback
                and self.status is Status.RUNNING
                and self.held > 0
            ):  # an at-close order the venue refused: leave at the next open instead
                self._time_fallback = True
                quantity = port.round_quantity(self.symbol, self.held)
                self._send(port, "time_limit", self.exit_side, quantity, "market", reduce_only=True)
            elif (
                role == "time_limit"
                and state != "canceled"
                and self.status is Status.RUNNING
                and self.held > 0
            ):  # the market exit was refused too: close like a stop, with bounded retries
                self._shutdown(port, CloseType.TIME_LIMIT)
        if (
            self._broker
            and role in _EXIT_ROLES
            and self.status is Status.RUNNING
            and self.held > 0
            and self._leg.get(role) == handle
            and self._exit_anchor is not None
        ):  # what is still held keeps its exit: the rest of a filled piece goes at once, an
            # expired day order when the session takes it, a refused or cancelled one later
            if again:
                self._again(port, role)
            elif state != "filled" and not killed:
                self._leg_ended(port, role, state, reason)
            self._sync_exits(port, self._exit_anchor)
        self._ended(port, role, handle)
        if role == "close" and self._broker and self.status is Status.SHUTTING_DOWN:
            if state == "filled":
                self._retry_close(port)  # the rest waited for its shares, or is not held
            else:
                self._close_refused(port, reason or state)

    def stop(self, port: ExecutorPort, close_type: CloseType = CloseType.EARLY_STOP) -> None:
        """Cancel every working order and close the position at market (a controller's stop)."""
        if self.status in (Status.TERMINATED, Status.SHUTTING_DOWN):
            return
        if self.status is Status.NOT_STARTED:
            self.status = Status.TERMINATED
            self.close_type = close_type
            return
        self._shutdown(port, close_type)

    # -- subclass hooks -------------------------------------------------------------------

    def _start(self, port: ExecutorPort) -> None:
        raise NotImplementedError

    def _update(self, port: ExecutorPort) -> None:
        raise NotImplementedError

    def _filled(
        self, port: ExecutorPort, role: str, handle: Handle, fill: ExecFill, entering: bool
    ) -> None:
        raise NotImplementedError

    def _order_closed(
        self,
        port: ExecutorPort,
        role: str,
        handle: Handle,
        state: str,
        reason: str,
        *,
        as_asked: bool = False,
    ) -> None:
        pass

    def _ended(self, port: ExecutorPort, role: str, handle: Handle) -> None:
        """Any order of this executor left the book (filled, cancelled, rejected, gone)."""

    def _wind_down(self, port: ExecutorPort) -> None:
        """A stopping executor can go on: the venue confirmed the cancels its close or its end
        waited for, an entry filled while it stops, or its alarm came.  The default closes what
        is held and ends once nothing is held and no order can fill any more."""
        self._retry_close(port)

    def _resume(self, port: ExecutorPort) -> None:
        """:attr:`wake_ns` came while running: send the exits that waited for their shares or
        their session."""
        if self._exit_anchor is not None:
            self._sync_exits(port, self._exit_anchor)

    def _kill_cancelled(self, port: ExecutorPort, state: str) -> bool:
        """Whether an order that ended in ``state`` was cancelled while the kill switch is armed
        or the node shuts down, on a venue that refuses what it cannot fill yet.  Both cancel
        every working order, so a cancel that comes then counts as theirs: a running executor
        sends such an exit again as soon as the switch is re-armed."""
        return (
            state == "canceled"
            and self.status is Status.RUNNING
            and self._broker
            and self._killed(port)
        )

    def _killed(self, port: ExecutorPort) -> bool:
        """Whether no order may go out, on a venue that refuses what it cannot fill yet: the
        kill switch is armed or the node is shutting down."""
        room = port.exit_room(self.symbol, self.exit_side, _ZERO, "limit")
        return room is not None and room.level == "error"

    def _day_order_ended(self, port: ExecutorPort, handle: Handle, state: str) -> bool:
        """Whether the order ``handle`` that ended in ``state`` is a day order the broker let
        expire.  Only a venue that refuses what it cannot fill yet works day orders for an
        executor; a running executor sends such an order again, for what is left of it
        (:meth:`_again`).  Any other expiry (an immediate-or-cancel order, self-trade
        prevention, a liquidation) ends the order like a refusal."""
        return (
            state == "expired"
            and self.status is Status.RUNNING
            and self._broker
            and port.is_day_order(handle)
        )

    def _again(self, port: ExecutorPort, key: str) -> None:
        """The day order ``key`` expired: it goes again when the session takes it.  One that
        expired while the session still takes orders (an early expiry, or a node whose clock is
        behind the venue's close) waits 1, 2, 4, ... up to 60 seconds first."""
        if port.opens_at(self.symbol, "limit") is None:
            self._backoff(port, key)

    def _backoff(self, port: ExecutorPort, key: str, at_ns: int | None = None) -> int:
        """The order ``key`` ended without filling: it goes again no earlier than ``at_ns``,
        else 1, 2, 4, ... up to 60 seconds later for each such end in a row.  Returns that
        count."""
        tries = self._retry.get(key, (0, 0))[0] + 1
        when = port.ts_ns + _gap_ns(tries) if at_ns is None else at_ns
        self._retry[key] = (tries, when)
        self._wake_at(port, when)
        return tries

    def _hold(self, port: ExecutorPort, key: str, at_ns: int | None) -> None:
        """The order ``key`` cannot go before ``at_ns`` (``None``: not known; it is asked
        again after the longest retry gap)."""
        at = port.ts_ns + _MAX_GAP_NS if at_ns is None else at_ns
        self._retry[key] = (self._retry.get(key, (0, 0))[0], at)
        self._wake_at(port, at)

    def _waits(self, port: ExecutorPort, key: str) -> bool:
        """Whether the order ``key`` must not go yet; the alarm is set for when it may."""
        retry = self._retry.get(key)
        if retry is None or port.ts_ns >= retry[1]:
            return False
        self._wake_at(port, retry[1])
        return True

    def _leg_ended(self, port: ExecutorPort, role: str, state: str, reason: str) -> None:
        """An exit order of a position still held was refused or ended at the venue: it goes
        again at the next session (1, 2, 4, ... up to 60 seconds later on a venue that trades
        around the clock).  The first such end in a row is logged as a warning, the fifth as
        an error; an order that had worked at the venue for ``_MAX_GAP_NS`` or longer starts
        a new row."""
        sent = self._leg_ns.pop(role, None)
        if sent is not None and port.ts_ns - sent >= _MAX_GAP_NS:
            self._retry.pop(role, None)
        ready = _next_session_ns(port.rules(self.symbol), port.ts_ns)
        tries = self._backoff(port, role, ready)
        if tries not in (1, _MAX_CLOSE_TRIES):
            return
        when = "at the next session" if ready is not None else "after a pause"
        times = "" if tries == 1 else f" {tries} times in a row"
        why = f" ({reason})" if reason else ""
        self._note(
            "warning" if tries == 1 else "error",
            f"executor {self.id}: its {role} order for {self.held} {self.symbol} was {state}"
            f"{times}{why}; it goes again {when}",
        )

    def _entries_wait(self, port: ExecutorPort, kind: str = "limit") -> bool:
        """Whether a new entry order waits: the session takes no ``kind`` order, or the kill
        switch is armed (on a venue that refuses what it cannot fill yet).  The alarm is set
        for when it may go (after the longest retry gap while the switch stays armed)."""
        ready = port.opens_at(self.symbol, kind)
        if ready is not None:
            self._wake_at(port, ready)
            return True
        if self._broker and self._killed(port):
            self._wake_at(port, None)
            return True
        return False

    def _ledger_gone(self, port: ExecutorPort) -> bool:
        """End the executor, with a warning, when the account no longer holds its side of the
        symbol (closed outside it, by hand), so that its exits never trade what another
        strategy holds.  Returns whether it ended."""
        if port.position(self.symbol) * self.direction > 0:
            return False
        room = port.exit_room(self.symbol, self.exit_side, _ZERO, "limit")
        if room is None or room.held > 0:
            return False
        side = _LONG_SHORT[self.side]
        self._note(
            "warning",
            f"executor {self.id}: the account holds no {side} {self.symbol} position any more "
            f"while it held {self.held} (closed outside it); it ends and sends no exit",
        )
        self._terminate(port, CloseType.EARLY_STOP, f"no {side} {self.symbol} position any more")
        return True

    def watched_levels(self) -> list[str]:
        """The exit levels this executor watches itself, as text (``"stop at 95"``)."""
        out = []
        for role in _WATCH_ORDER:
            watch = self._watched.get(role)
            if watch is None:
                continue
            trail = watch.order.trail is not None
            level = watch.state.level if trail else watch.order.trigger_price
            out.append(f"{role} (not active yet)" if level is None else f"{role} at {level}")
        return out

    def _check_blind(self, port: ExecutorPort) -> None:
        """On a feed of ticks of the symbol, log once, as a warning, that the position is held,
        its levels are watched here and no usable price came for ``_BLIND_NS`` while the
        venue's session takes orders; again once a price came back and went away.  On bars
        alone a level is judged at each bar."""
        if not self._ticked or not self._watched or self.held <= 0 or self._blind:
            return
        ready = port.opens_at(self.symbol, "limit")
        if ready is not None:  # no price is due before the session opens
            self._priced_ns = max(self._priced_ns, ready)
            self._wake_at(port, ready + _BLIND_NS)
            return
        due = self._priced_ns + _BLIND_NS
        if port.ts_ns < due:
            self._wake_at(port, due)
            return
        self._blind = True
        quiet = (port.ts_ns - self._priced_ns) // NS_PER_SECOND
        self._note(
            "warning",
            f"executor {self.id}: {self.held} {self.symbol} held and no usable price of it for "
            f"{quiet} s, so its watched levels ({', '.join(self.watched_levels())}) are not "
            "checked; check the market data",
        )

    def _reject_reason(self, port: ExecutorPort, rules: MarketRules | None) -> str | None:
        """Why the executor cannot run on this venue (``None``: it can).  The default rejects a
        short entry where the rules forbid short selling."""
        if self.side is Side.SELL and rules is not None and not rules.allow_short:
            return f"short selling not allowed on {rules.id}"
        return None

    # -- order helpers --------------------------------------------------------------------

    def _send(
        self,
        port: ExecutorPort,
        role: str,
        side: Side,
        quantity: Decimal,
        kind: str,
        *,
        symbol: str | None = None,
        **kwargs: Any,
    ) -> Handle | None:
        handle = port.submit(
            symbol or self.symbol,
            side,
            quantity,
            kind,
            tag=f"{self.id}:{role}".strip(":"),
            **kwargs,
        )
        if handle is None or handle == 0 or handle == "":
            self.warnings.append(f"{role} order not sent: {port.last_error or 'rounds to zero'}")
            return None
        self.orders[handle] = role
        self._live.add(handle)
        return handle

    def _cancel(self, port: ExecutorPort, handle: Handle | None) -> None:
        """Cancel a working order.  On a venue that refuses what it cannot fill yet the order
        is followed until the venue confirms its end: it may fill until then."""
        if handle is not None and handle in self._live:
            self._live.discard(handle)
            if self._broker:  # asked again until the venue confirms it (:meth:`_chase_cancels`)
                if not self._cancelling:
                    self._cancel_checks = 0
                self._cancelling.add(handle)
                self._wake_at(port, port.ts_ns + _gap_ns(self._cancel_checks + 1))
            port.cancel(handle)

    def _cancel_all(self, port: ExecutorPort) -> None:
        for handle in list(self._live):
            self._cancel(port, handle)
        self._leg.clear()
        self._leg_state.clear()
        self._watched.clear()

    def _scan_closed(self, port: ExecutorPort) -> None:
        for handle in list(self._live):
            if not port.is_open(handle):
                self.on_order(port, handle, "closed")
                if self.status is Status.TERMINATED:
                    return

    def _terminate(self, port: ExecutorPort, close_type: CloseType, reason: str = "") -> None:
        """End the executor: cancel what works.  On a venue that refuses what it cannot fill
        yet it ends only once the venue confirmed the end of every order it cancelled (until
        then it is ``SHUTTING_DOWN`` and closes what such an order still fills)."""
        self._cancel_all(port)
        self._replacing.clear()
        if self._broker and self._cancelling:
            self.status = Status.SHUTTING_DOWN
            self._closing_type = close_type
            self.reason = reason or self.reason
            self._wake_at(port, port.ts_ns + _gap_ns(self._cancel_checks + 1))
            return
        self._cancelling.clear()
        self.wake_ns = None
        self.status = Status.TERMINATED
        self.close_type = close_type
        self.reason = reason or self.reason
        self.closed_ts = port.ts_ns

    def _fail(self, port: ExecutorPort, reason: str) -> None:
        self.warnings.append(reason)
        self._terminate(port, CloseType.FAILED, reason)

    def _settlement(self, port: ExecutorPort, fill: ExecFill) -> None:
        rules = port.rules(self.symbol)  # the rules in force on the fill's bar: its trade date
        if rules is None or rules.settlement_days <= 0 or self.side is not Side.BUY:
            return
        from vietquant.markets.vn_history import share_release

        release = share_release(rules, from_ns(fill.ts_ns).astimezone(rules.calendar.tz).date())
        self.settlement_blocked_until = release.day
        self.settlement_release_at = release.at

    def settlement_blocked(self, port: ExecutorPort) -> bool:
        """True while the position cannot yet be sold (T+n) and exits are pending."""
        until = self.settlement_blocked_until
        if until is None or self.held == 0:
            return False
        rules = port.rules(self.symbol)
        if rules is None:
            return False
        today = from_ns(port.ts_ns).astimezone(rules.calendar.tz).date()
        return today < until

    # -- exits ----------------------------------------------------------------------------

    def _barriers(self) -> Barriers:
        return self.config.barriers

    def _plan_legs(
        self, port: ExecutorPort, anchor: Decimal, quantity: Decimal
    ) -> dict[str, dict[str, Any]]:
        b = self._barriers()
        sign = self.direction
        rp = port.round_price
        legs: dict[str, dict[str, Any]] = {}

        def level(fraction: Decimal, away: bool) -> Decimal:
            move = fraction if (away == (sign > 0)) else -fraction
            return rp(self.symbol, anchor * (_ONE + move), self.exit_side)

        ladder = self._ladder(port)

        def stop_at(raw: Decimal, asked: str) -> Decimal:
            """A stop trigger on the price grid, never on or past the entry (``anchor``); one
            that rounding moves by more than a fifth of the asked distance is logged once."""
            trigger = stop_level(self.exit_side, raw, ladder, anchor)  # type: ignore[arg-type]
            if abs(trigger - raw) * 5 > abs(anchor - raw):
                away = abs(anchor - trigger) / anchor * 100
                step = abs(rp(self.symbol, raw, Side.BUY) - rp(self.symbol, raw, Side.SELL))
                where = "below" if sign > 0 else "above"
                note = (
                    f"executor {self.id}: {asked} is at {trigger:,}, "
                    f"{away.quantize(Decimal('0.1')).normalize():f}% {where} the entry: one "
                    f"price step is {step:,}"
                )
                if note not in self.warnings:
                    self._note("warning", note)
            return trigger

        if b.stop_loss is not None:
            pct = (b.stop_loss * 100).normalize()
            trigger = stop_at(anchor * (_ONE - b.stop_loss * sign), f"a stop of {pct:f}%")
            if trigger > 0:
                if b.stop_loss_order == "stop_limit":
                    beyond = trigger * (_ONE - b.stop_limit_offset * sign)
                    legs["stop"] = {
                        "kind": "stop_limit",
                        "trigger": trigger,
                        "limit": rp(self.symbol, beyond, self.exit_side),
                    }
                else:
                    legs["stop"] = {"kind": "stop", "trigger": trigger}
        if b.max_loss is not None and quantity > 0:
            gap = b.max_loss / (quantity * self._multiplier)
            trigger = stop_at(anchor - gap * sign, f"a max loss of {b.max_loss}")
            if trigger > 0:
                legs["max_loss"] = {"kind": "stop", "trigger": trigger}
        if b.take_profit is not None:
            target = level(b.take_profit, away=True)
            if b.take_profit_order == "market":
                legs["take_profit"] = {"kind": "mit", "trigger": target}
            else:
                legs["take_profit"] = {"kind": "limit", "limit": target}
        if b.trailing_delta is not None:
            activation = None
            if b.trailing_activation is not None:
                activation = rp(
                    self.symbol, anchor * (_ONE + b.trailing_activation * sign), self.exit_side
                )
            legs["trail"] = {
                "kind": "trailing_stop",
                "trail": Trail(TrailKind.BPS, b.trailing_delta * _BPS, activation),
            }
        return legs

    def _sync_exits(self, port: ExecutorPort, anchor: Decimal) -> None:
        """Create the exit legs for the held quantity, or amend the ones that exist (new size and
        levels).  Legs created together form one OUO group.  A leg whose order the venue cannot
        keep is watched here instead (:meth:`_check_watched`).  A leg the venue cannot amend is
        cancelled and sent again; on a venue that does not enforce reduce-only the new one goes
        out once the venue confirms the cancel.  Where the venue refuses what it cannot fill yet,
        a leg is sized to what :meth:`ExecutorPort.exit_room` allows now (settled shares, one
        order's worth) and grown when :attr:`wake_ns` comes, and a leg the venue refused or
        ended goes again when its retry time has come (:meth:`_leg_ended`)."""
        self._exit_anchor = anchor
        quantity = port.round_quantity(self.symbol, self.held)
        if quantity <= 0:
            return
        created: list[Handle] = []
        for role, spec in self._plan_legs(port, anchor, quantity).items():
            kind = spec["kind"]
            if kind in _CONDITIONAL_KINDS and not port.holds_conditional(self.symbol, kind):
                self._watch(port, role, spec, quantity, anchor)
                continue
            handle = self._leg.get(role)
            if handle is not None and handle in self._replacing:
                continue  # sent with the current size once the old one's cancel is confirmed
            live = handle is not None and handle in self._live
            if not live and self._waits(port, role):
                continue  # refused or ended at the venue: it goes again at its retry time
            size = quantity
            price = spec.get("limit") or spec.get("trigger")
            room = port.exit_room(
                self.symbol, self.exit_side, quantity, kind, handle if live else None, price
            )
            if room is not None and room.quantity < quantity:
                size = port.round_quantity(self.symbol, room.quantity)
                if room.reason:
                    self._wake_at(port, room.ready_ns)
                if size <= 0:
                    continue  # nothing of it can go yet; a working one keeps its size
            state = (spec.get("limit"), spec.get("trigger"), size)
            if live:
                old = self._leg_state.get(role)
                if old == state:
                    continue
                changes: dict[str, Any] = {}
                if old is None or old[2] != size:
                    changes["quantity"] = size
                if spec["kind"] == "limit" and (old is None or old[0] != spec.get("limit")):
                    changes["price"] = spec["limit"]
                if spec["kind"] in ("stop", "mit", "stop_limit") and (
                    old is None or old[1] != spec.get("trigger")
                ):
                    changes["trigger"] = spec["trigger"]
                if not changes or port.modify(handle, **changes):
                    self._leg_state[role] = state
                    continue
                self._cancel(port, handle)
                if not port.enforces_reduce_only(self.symbol):
                    # the venue would let the old order and its replacement fill together
                    self._replacing.add(handle)
                    continue
            handle = self._send(
                port,
                role,
                self.exit_side,
                size,
                spec["kind"],
                limit=spec.get("limit"),
                trigger=spec.get("trigger"),
                trail=spec.get("trail"),
                reduce_only=True,
            )
            if handle is not None:
                self._leg[role] = handle
                self._leg_state[role] = state
                created.append(handle)
                if self._broker:
                    self._leg_ns[role] = port.ts_ns
            elif self._broker:
                self._leg_ended(port, role, "not sent", port.last_error)
        if len(created) > 1:
            try:
                port.link("ouo", created)
            except NotImplementedError as exc:  # a broker without OCO / OUO orders
                self.warnings.append(f"exit orders not linked: {exc}")

    def _ladder(self, port: ExecutorPort) -> Instrument:
        """The symbol's price rounding for the trailing-stop arithmetic, which only rounds an
        executor's trail (in basis points)."""
        return _Ladder(port, self.symbol)  # type: ignore[return-value]

    def _watch(
        self,
        port: ExecutorPort,
        role: str,
        spec: Mapping[str, Any],
        quantity: Decimal,
        anchor: Decimal,
    ) -> None:
        """Watch the exit ``role`` here, at the levels of ``spec``.  A level that moves (a DCA
        re-priced at its new average) is set anew, an unchanged one keeps its age; a trailing
        stop keeps its running state, as an amended trailing order does, and starts from the
        ``anchor`` (the entry fill price), as a bracket's trailing exit starts from its
        parent's fill."""
        watch = self._watched.get(role)
        if watch is not None and watch.order.trail is not None:
            return
        order = Order(
            0,
            self.symbol,
            self.exit_side,
            quantity,
            _CONDITIONAL_KINDS[spec["kind"]],
            spec.get("limit"),
            trigger_price=spec.get("trigger"),
            trail=spec.get("trail"),
            reduce_only=True,
        )
        if watch is not None:
            if (watch.order.trigger_price, watch.order.limit_price) != (
                order.trigger_price,
                order.limit_price,
            ):
                watch.set_ns, watch.opened = port.ts_ns, False
            watch.order = order
            return
        if not self._watched:  # the wait for a usable price starts now
            self._priced_ns, self._blind = port.ts_ns, False
        watch = self._watched[role] = _Watch(order, port.ts_ns)
        if order.trail is not None:
            init_trail(order, watch.state, self._ladder(port), anchor)

    def _check_watched(self, port: ExecutorPort, tick: bool) -> None:
        """Close the position once the price reaches a watched exit level, judged only on an
        event of the executor's own symbol and only on market data made and received after the
        level was set.  A tick uses :meth:`ExecutorPort.tick`: a trade, or the mid of a quote
        whose ask is at most ``_NARROW`` times its bid, in continuous trading.  A one-sided or
        wider quote counts only for a stop (not a trailing one), and only when the last trade,
        made after the level was set, is at or past it, or the book is locked limit-down against
        the exit (:meth:`_locked`): a stray order on one side never fires it.  A bar counts from the
        first one that closes after the level was set: that one at its close only, since its
        high and low may predate the level, later ones at their high and low, as an order's.  A
        level reached goes through :meth:`_shutdown`."""
        if not port.is_fresh(self.symbol):
            return
        bar = None if tick else port.bar(self.symbol)
        if not tick and bar is None:
            return
        ladder = self._ladder(port)
        for role in _WATCH_ORDER:
            watch = self._watched.get(role)
            if watch is None:
                continue
            order, state = watch.order, watch.state
            if bar is None:
                seen_now = port.tick(self.symbol, watch.set_ns)
                if seen_now is None:
                    continue
                bid, ask, made_ns, trade = seen_now
                if trade:
                    assert bid is not None
                    hit, level = self._touched(order, state, bid, ladder)
                    seen = f"price {bid}"
                elif not port.continuous(self.symbol, made_ns):
                    continue  # an auction, a break or a closed market: its book is no price
                elif bid is not None and ask is not None and ask <= bid * _NARROW:
                    price = (bid + ask) / 2
                    hit, level = self._touched(order, state, price, ladder)
                    seen = f"price {price}"
                elif order.trail is None:
                    level = order.trigger_price
                    last = port.last_trade(self.symbol, watch.set_ns)
                    hit = last is not None and self._touched(order, state, last, ladder)[0]
                    if not hit and order.type is not OrderType.MIT:
                        hit = self._locked(port, order.side, bid, ask)
                    if not hit:
                        continue  # such a quote proves nothing of the price
                    seen = f"bid {bid}, ask {ask}, last trade {last}"
                else:
                    continue
            elif bar.ts_ns <= watch.set_ns:
                continue  # it closed before the level was set
            elif not watch.opened:
                watch.opened = True
                hit, level = self._touched(order, state, bar.close, ladder)
                seen = f"bar close {bar.close}"
            else:
                side, level = order.side, order.trigger_price
                if order.trail is not None:
                    level = state.level if state.active else None
                    hit = level is not None and stop_hit(side, level, bar) is not None
                    if not hit:
                        update_trail(order, state, bar, ladder)
                else:
                    assert level is not None
                    stop = order.type in (OrderType.STOP, OrderType.STOP_LIMIT)
                    hit = (stop_hit if stop else touch_hit)(side, level, bar) is not None
                seen = f"bar low {bar.low}, high {bar.high}"
            self._priced_ns, self._blind = port.ts_ns, False
            if hit:
                self._shutdown(port, _ROLE_CLOSE[role], f"{role} level {level} reached ({seen})")
                return

    def _locked(
        self, port: ExecutorPort, side: Side, bid: Decimal | None, ask: Decimal | None
    ) -> bool:
        """Whether a book in continuous trading is locked against an exit to ``side``: for a
        sell (a long's stop) no bid at all and the best offer at today's floor, a limit-down
        market; for a buy no offer and the best bid at the ceiling."""
        floor, ceiling = port.band(self.symbol)
        if side is Side.SELL:
            return bid is None and ask is not None and floor is not None and ask <= floor
        return ask is None and bid is not None and ceiling is not None and bid >= ceiling

    @staticmethod
    def _touched(
        order: Order, state: CondState, price: Decimal, ladder: Instrument
    ) -> tuple[bool, Decimal | None]:
        """Whether one ``price`` reaches the watched ``order``, and its level; a trailing stop
        first folds the price into its state."""
        if order.trail is not None:
            return trail_tick(order.side, order.trail, state, price, ladder), state.level
        level = order.trigger_price
        assert level is not None
        return price_hit(order.side, level, price, stop=order.type is not OrderType.MIT), level

    def _check_time_limit(
        self, port: ExecutorPort, since_bar: int | None, since_ts: int | None
    ) -> None:
        """Arm the time-limit exit when the holding period is over (no-op without a limit)."""
        limit = self._barriers().time_limit
        if limit is None or self._time_armed or since_ts is None:
            return
        if isinstance(limit, timedelta):
            if port.ts_ns - since_ts < int(limit.total_seconds() * 1_000_000_000):
                return
            mode = "open"
        else:
            if since_bar is None:
                return
            mode = self._barriers().time_limit_order
            elapsed = self.bars - since_bar
            if elapsed < (limit - 2 if mode == "close" else limit - 1):
                return
        quantity = port.round_quantity(self.symbol, self.held)
        if quantity <= 0:
            return
        self._time_armed = True
        if not port.enforces_reduce_only(self.symbol):
            # the working take profit or stop would fill alongside the exit: cancel them first
            self._shutdown(port, CloseType.TIME_LIMIT)
            return
        kind = "atc" if mode == "close" else "market"
        handle = self._send(port, "time_limit", self.exit_side, quantity, kind, reduce_only=True)
        if handle is None and mode == "close":
            self._send(port, "time_limit", self.exit_side, quantity, "market", reduce_only=True)

    def _exit_filled(self, port: ExecutorPort, role: str) -> bool:
        """After an exit fill: finish when flat (:meth:`_flat`).  Returns True if the executor
        terminated."""
        if self.held > 0:
            if not self._flat(port):
                return False
            self.held = _ZERO  # less than one lot: it cannot be sold
        close = self._closing_type if role == "close" else _ROLE_CLOSE.get(role)
        self._terminate(port, close or CloseType.COMPLETED)
        return True

    def _flat(self, port: ExecutorPort) -> bool:
        """Whether what the executor still holds after one of its exits filled is less than one
        lot, on a venue that refuses what it cannot fill yet: it cannot be sold, so the executor
        is flat.  More than that while the account holds less than one lot of its side (another
        strategy traded against it) is logged once as a warning; the executor stays open, and
        its close finds the account without that position."""
        if not self._broker:
            return False
        if port.round_quantity(self.symbol, self.held) <= 0:
            return True
        room = port.exit_room(self.symbol, self.exit_side, _ZERO, "limit")
        if room is not None and port.round_quantity(self.symbol, room.held) <= 0:
            side = _LONG_SHORT[self.side]
            note = (
                f"executor {self.id}: it holds {self.held} {self.symbol} after its exit filled, "
                f"but the account holds less than one lot of a {side} position"
            )
            if note not in self.warnings:
                self._note("warning", note)
        return False

    # -- shutdown -------------------------------------------------------------------------

    def _shutdown(self, port: ExecutorPort, close_type: CloseType, reason: str = "") -> None:
        if not port.enforces_reduce_only(self.symbol):
            # the venue would fill a working order and the close alike: wait for its cancels
            self._cancelling.update(h for h in self._live | self._replacing if port.is_open(h))
            self._replacing.clear()
        self._cancel_all(port)
        if self.held <= 0:
            self._terminate(port, close_type, reason)
            return
        self.status = Status.SHUTTING_DOWN
        self._closing_type = close_type
        self.reason = reason or self.reason
        self._close_tries = 0
        self._cancel_checks = 0
        self._retry.pop("close", None)
        self._waited = ""
        self._last_try_ns = port.ts_ns
        if self._broker and self._cancelling:  # a venue that refuses what it cannot fill yet
            self._wake_at(port, port.ts_ns + _gap_ns(1))  # asks again for unconfirmed cancels
        self._retry_close(port)

    def _chase_cancels(self, port: ExecutorPort) -> None:
        """Cancels are not confirmed yet: forget the orders the venue no longer lists and ask
        again for the others (the caller goes on with :meth:`_wind_down`).  After
        ``_MAX_CLOSE_TRIES`` rounds the executor fails, or on a venue that refuses what it
        cannot fill yet logs one error and keeps asking, 1, 2, 4, ... up to 60 seconds apart,
        while the executor runs as while it closes."""
        self._cancelling = {h for h in self._cancelling if port.is_open(h)}
        if not self._cancelling:
            self._cancel_checks = 0
            return
        self._cancel_checks += 1
        roles = ", ".join(sorted({self.orders.get(h, "?") for h in self._cancelling}))
        if self._broker:
            if self._cancel_checks == _MAX_CLOSE_TRIES:
                closing = self.status is Status.SHUTTING_DOWN
                what = self._what() if closing else f"executor {self.id}"
                held = f"{self.held} {self.symbol} still held; " if self.held > 0 else ""
                self._note(
                    "error",
                    f"{what}: {held}the venue has not confirmed the cancel of the "
                    f"{roles} order(s) after {self._cancel_checks + 1} requests"
                    f"{' and the executor waits for it' if closing else ''}; asking again; "
                    "check the orders at the broker",
                )
            self._wake_at(port, port.ts_ns + _gap_ns(self._cancel_checks + 1))
        elif self._cancel_checks >= _MAX_CLOSE_TRIES:
            self._fail(
                port,
                f"close order not sent: the venue has not confirmed the cancel of the {roles} "
                "order(s) and does not enforce reduce-only; check the position and the orders "
                "at the broker",
            )
            return
        self._last_try_ns = port.ts_ns
        for handle in self._cancelling:
            port.cancel(handle)

    def _retry_close(self, port: ExecutorPort) -> None:
        waits = self._cancelling and not port.enforces_reduce_only(self.symbol)
        if waits or any(self.orders.get(h) == "close" for h in self._live):
            return
        if self._broker:
            self._close_now(port)
            return
        if self._close_tries >= _MAX_CLOSE_TRIES:
            self._fail(port, "close order could not be placed")
            return
        self._close_tries += 1
        quantity = port.round_quantity(self.symbol, self.held)
        if quantity <= 0:
            self._terminate(port, self._closing_type or CloseType.EARLY_STOP)
            return
        self._last_try_ns = port.ts_ns
        self._send(port, "close", self.exit_side, quantity, "market", reduce_only=True)

    def _close_now(self, port: ExecutorPort) -> None:
        """Send what the venue takes of the close now (:meth:`ExecutorPort.exit_room`).  A wait
        known in advance (kill switch, a session without market orders, unsettled shares) sends
        nothing and is logged once; the rest goes when :attr:`wake_ns` comes, a refused one at
        its retry time (:meth:`_close_refused`).  With no position left in the account the
        executor ends."""
        if self._waits(port, "close"):
            return
        quantity = port.round_quantity(self.symbol, self.held)
        closing = self._closing_type or CloseType.EARLY_STOP
        if quantity <= 0:
            self._terminate(port, closing)
            return
        room = port.exit_room(self.symbol, self.exit_side, quantity, "market")
        assert room is not None
        if room.held <= 0:
            side = _LONG_SHORT[self.side]
            self._terminate(
                port,
                closing,
                f"{self._what()}: the account holds no {side} {self.symbol} position any more "
                f"(closed outside this executor) while {self.held} were still to close",
            )
            return
        size = port.round_quantity(self.symbol, room.quantity)
        held_back = bool(room.reason) and size < min(quantity, room.held)
        # the wait the close is told to be in ("" when none): its level and its end, or what its
        # reason says before the first ":" (the rest can carry a price that changes), so a halt
        # after a close the venue announced is told.  One that ends within a second (the order
        # rate window) is not told: a wait already told stays told
        wait = ""
        if held_back:
            if room.ready_ns is None:
                wait = f"{room.level} {room.reason.split(':')[0]}"
            elif room.ready_ns - port.ts_ns > NS_PER_SECOND:
                wait = f"{room.level} {room.ready_ns}"
        if size > 0:
            self._last_try_ns = port.ts_ns
            handle = self._send(port, "close", self.exit_side, size, "market", reduce_only=True)
            if handle is None:
                self._close_refused(port, port.last_error or "rounds to zero")
                return
            # the end of a wait that was reported goes the same way, once the order was not
            # refused as it was sent (that refusal comes back as its end: tried again); a part
            # sent while the same wait holds the rest (one order at a time) ends nothing
            if self._waited and wait != self._waited and port.is_open(handle):
                rules = port.rules(self.symbol)  # none: an instrument without market rules
                since = from_ns(self._waited_ns).astimezone(
                    UTC if rules is None else rules.calendar.tz
                )
                self._waited = ""
                gone = f"it waited since {since:%Y-%m-%d %H:%M}"
                self._exit_wait(
                    "warning",
                    f"{self._what()}: the close of {size} {self.symbol} goes now; {gone}",
                    "gone",
                    gone,
                )
        # told once per wait; after one that says the close cannot be sent, a wait that does
        # not say so is not told (a restricted share between its auctions, the calendar after
        # the kill switch was re-armed): next comes that the close goes, or another such wait
        if (
            wait
            and wait != self._waited
            and not (self._waited and self._blocked and room.level != "error")
        ):
            if not self._waited:
                self._waited_ns = port.ts_ns
            self._waited = wait
            self._blocked = room.level == "error"
            self._exit_wait(
                room.level,
                f"{self._what()}: {self.held} {self.symbol} still held; the close waits: "
                f"{room.reason}",
                "blocked" if room.level == "error" else "waiting",
                room.reason,
            )
        if held_back and size <= 0:  # a partial close sends the rest when it fills
            self._wake_at(port, room.ready_ns)

    def _close_refused(self, port: ExecutorPort, reason: str) -> None:
        """A close the venue or the risk engine refused: try again after 1, 2, 4, ... up to 60
        seconds, whatever wakes the executor before; the fifth refusal in a row is logged as an
        error."""
        tries = self._backoff(port, "close")
        if tries == _MAX_CLOSE_TRIES:
            self._note(
                "error",
                f"{self._what()}: {self.held} {self.symbol} still held; the close was refused "
                f"{tries} times in a row ({reason}); trying again, at most every "
                f"{_MAX_GAP_NS // NS_PER_SECOND} s",
            )

    def _wake_at(self, port: ExecutorPort, at_ns: int | None) -> None:
        """Ask the host to call :meth:`wake` at ``at_ns`` (``None``: when the longest retry gap
        has passed); an earlier request stands."""
        at = port.ts_ns + _MAX_GAP_NS if at_ns is None else max(at_ns, port.ts_ns)
        if self.wake_ns is None or at < self.wake_ns:
            self.wake_ns = at

    def _note(self, level: str, message: str) -> None:
        """A message the host logs at ``level``; it also goes to :attr:`warnings`."""
        self.warnings.append(message)
        self.notes.append((level, message))

    def _exit_wait(self, level: str, message: str, state: str, reason: str) -> None:
        """A held-back market close starts to wait (``waiting``; ``blocked`` when nothing may
        go), or goes after a wait (``gone``): the host logs it and pushes it to the user."""
        self.warnings.append(message)
        self.exit_waits.append((level, message, state, reason))

    def _what(self) -> str:
        """What the close is for: the level reached, or the close type."""
        closing = self._closing_type or CloseType.EARLY_STOP
        return self.reason or f"{closing.value} of executor {self.id}"


# --------------------------------------------------------------------------- position executor


class PositionExecutor(Executor):
    """Entry plus triple barrier (stop loss, take profit, time limit) and a trailing stop.

    The exits are placed when the entry first fills, anchored at that fill price, sized to the
    filled quantity (amended if the entry fills in several parts) and linked as an OUO group.
    ``close_type`` is the exit that ended it."""

    kind = "position"

    def _start(self, port: ExecutorPort) -> None:
        cfg: PositionConfig = self.config
        quantity = port.round_quantity(self.symbol, cfg.quantity)
        if quantity <= 0:
            self._fail(port, f"quantity {cfg.quantity} rounds to zero lots")
            return
        limit = None
        if cfg.entry != "market":
            limit = cfg.entry_price
            if limit is None:
                last = port.price(self.symbol)
                if last is None:
                    self._fail(port, "no price to place the limit entry from")
                    return
                sign = 1 if self.side is Side.BUY else -1
                limit = last * (_ONE - cfg.entry_offset * sign)  # type: ignore[operator]
            limit = port.round_price(self.symbol, limit, self.side)
        handle = self._send(
            port,
            "entry",
            self.side,
            quantity,
            "market" if limit is None else "limit",
            limit=limit,
            post_only=cfg.entry == "limit_maker",
        )
        if handle is None:
            self._fail(port, port.last_error or "entry order not sent")
            return
        self._entry: Handle | None = handle
        self._anchor: Decimal | None = None
        self._entry_limit = limit
        self._entry_left = quantity  # what the limit entry has still to buy (or sell)
        self._entry_due = False  # an expired limit entry waits for the next session

    def _resume(self, port: ExecutorPort) -> None:
        super()._resume(port)
        if self._entry_due and self.status is Status.RUNNING:
            self._enter_again(port)

    def _enter_again(self, port: ExecutorPort) -> None:
        """Send the rest of a limit entry the broker let expire, once the session takes it, its
        retry time has come and no kill switch is armed."""
        self._entry_due = True
        if self._waits(port, "entry") or self._entries_wait(port):
            return
        self._entry_due = False
        self._entry = self._send(
            port,
            "entry",
            self.side,
            self._entry_left,
            "limit",
            limit=self._entry_limit,
            post_only=self.config.entry == "limit_maker",
        )
        if self._entry is None and self.held == 0:
            self._fail(port, port.last_error or "entry order not sent")

    def _update(self, port: ExecutorPort) -> None:
        cfg: PositionConfig = self.config
        timeout = cfg.entry_timeout
        if (
            timeout is not None
            and (self._entry in self._live or self._entry_due)
            and self.bars >= timeout
            and self.status is Status.RUNNING
        ):
            self._cancel(port, self._entry)
            self._entry_due = False
            self.warnings.append(f"entry cancelled after {timeout} bars")
            if self.held == 0:
                self._terminate(port, CloseType.ENTRY_TIMEOUT)
                return
        self._check_time_limit(port, self._fill_bar, self.opened_ts)

    def _filled(
        self, port: ExecutorPort, role: str, handle: Handle, fill: ExecFill, entering: bool
    ) -> None:
        if entering:
            self._retry.pop("entry", None)
            if self._anchor is None:
                self._anchor = fill.price
            if self._barriers().any and self.status is Status.RUNNING:  # not while closing
                self._sync_exits(port, self._anchor)
            return
        self._exit_filled(port, role)

    def _order_closed(
        self,
        port: ExecutorPort,
        role: str,
        handle: Handle,
        state: str,
        reason: str,
        *,
        as_asked: bool = False,
    ) -> None:
        if role == "entry":
            timeout = self.config.entry_timeout
            if (
                self._entry_limit is not None
                and (timeout is None or self.bars < timeout)
                and self._day_order_ended(port, handle, state)
            ):  # a day entry the broker let expire: its rest goes again at the next session
                left = self._entry_left - self._handle_qty.get(handle, _ZERO)
                self._entry_left = port.round_quantity(self.symbol, left)
                if self._entry_left > 0:
                    self._again(port, "entry")
                    self._enter_again(port)
                    return
            if self.held == 0 and self.status is Status.RUNNING:
                self._fail(port, reason or f"entry order {state}")
        elif role == "close":
            pass  # _retry_close places it again at the next bar (a second later on ticks)


# --------------------------------------------------------------------------- DCA executor


class _Rung:
    __slots__ = ("handle", "price", "quantity", "state")

    def __init__(self, price: Decimal, quantity: Decimal) -> None:
        self.price = price
        self.quantity = quantity
        self.state = "pending"  # pending | placed | filled | dead
        self.handle: Handle | None = None


class DcaExecutor(Executor):
    """A ladder of entries with exits on the average price (Hummingbot's DCAExecutor).

    After every level fill the take profit, stop and maximum-loss levels are re-computed from the
    new average price and the exit orders are amended to the new size.  Without any barrier the
    executor completes (``COMPLETED``) once every level has filled."""

    kind = "dca"

    def _start(self, port: ExecutorPort) -> None:
        cfg: DcaConfig = self.config
        reference = cfg.reference_price or port.price(self.symbol)
        sign = 1 if self.side is Side.BUY else -1
        self.rungs: list[_Rung] = []
        for level in cfg.levels:
            if level.price is not None:
                price = level.price
            elif reference is None:
                self._fail(port, "offset levels need a reference price")
                return
            else:
                price = reference * (_ONE - level.offset * sign)  # type: ignore[operator]
            price = port.round_price(self.symbol, price, self.side)
            quantity = level.amount / price if cfg.amount_unit == "quote" else level.amount
            quantity = port.round_quantity(self.symbol, quantity)
            if price <= 0 or quantity <= 0:
                self._fail(port, f"DCA level at {price} rounds to zero lots")
                return
            self.rungs.append(_Rung(price, quantity))
        if cfg.mode == "maker":
            self._place_makers(port)

    def _in_bounds(self, rung: _Rung, last: Decimal | None) -> bool:
        bounds = self.config.activation_bounds
        if bounds is None or last is None:
            return True
        return abs(rung.price - last) / last <= bounds

    def _place_makers(self, port: ExecutorPort) -> None:
        """Place the pending levels inside the activation bounds (when the session takes orders
        at their price, no kill switch is armed and their retry time has come); cancel placed
        ones that left the bounds unfilled.  On a venue that refuses what it cannot fill yet a
        cancelled level goes again, for what its old order did not fill, only once the venue
        confirmed that order's end, and a level outside the day's price band waits for the
        next session's band."""
        last = port.price(self.symbol)
        due = {
            i
            for i, rung in enumerate(self.rungs)
            if rung.state == "pending"
            and (rung.handle is None or rung.handle not in self._cancelling)
            and self._in_bounds(rung, last)
            and not self._waits(port, f"level{i}")
        }
        go = bool(due) and not self._entries_wait(port)
        for i, rung in enumerate(self.rungs):
            if i in due and go:
                if rung.handle is not None:  # its old order's end is confirmed: what it left
                    filled = self._handle_qty.get(rung.handle, _ZERO)
                    rung.quantity = port.round_quantity(self.symbol, rung.quantity - filled)
                    rung.handle = None
                ready = port.opens_at(self.symbol, "limit", rung.price)
                if ready is not None:
                    self._hold(port, f"level{i}", ready)
                    continue
                rung.handle = self._send(
                    port, "level", self.side, rung.quantity, "limit", limit=rung.price
                )
                rung.state = "placed" if rung.handle is not None else "dead"
            elif (
                rung.state == "placed"
                and not self._in_bounds(rung, last)
                and not self._handle_qty.get(rung.handle)
            ):
                self._cancel(port, rung.handle)
                rung.state = "pending"
                if not self._broker:
                    rung.handle = None

    def _resume(self, port: ExecutorPort) -> None:
        super()._resume(port)
        if self.config.mode == "maker" and self.status is Status.RUNNING:
            self._place_makers(port)

    def _update(self, port: ExecutorPort) -> None:
        last = port.price(self.symbol)
        if self.config.mode == "maker":
            self._place_makers(port)
        elif last is not None:
            buy = self.side is Side.BUY
            crossed = [
                rung
                for rung in self.rungs
                if rung.state == "pending"
                and (last <= rung.price if buy else last >= rung.price)
                and self._in_bounds(rung, last)
            ]
            if crossed and not self._entries_wait(port, "market"):
                for rung in crossed:
                    rung.handle = self._send(port, "level", self.side, rung.quantity, "market")
                    rung.state = "placed" if rung.handle is not None else "dead"
        self._check_time_limit(port, self._fill_bar, self.opened_ts)
        if self.status is Status.RUNNING and all(r.state in ("filled", "dead") for r in self.rungs):
            if self.held == 0:
                self._fail(port, "no DCA level could be filled")
            elif not self._barriers().any:
                self._terminate(port, CloseType.COMPLETED)

    def _filled(
        self, port: ExecutorPort, role: str, handle: Handle, fill: ExecFill, entering: bool
    ) -> None:
        if entering:
            for i, rung in enumerate(self.rungs):
                if rung.handle == handle:
                    self._retry.pop(f"level{i}", None)
                    if self._handle_qty[handle] >= rung.quantity:
                        rung.state = "filled"
            if self._barriers().any and self.status is Status.RUNNING:  # not while closing
                self._sync_exits(port, self.avg_entry)
            return
        self._exit_filled(port, role)

    def _order_closed(
        self,
        port: ExecutorPort,
        role: str,
        handle: Handle,
        state: str,
        reason: str,
        *,
        as_asked: bool = False,
    ) -> None:
        if role == "level":
            again = self.config.mode == "maker" and self._day_order_ended(port, handle, state)
            for i, rung in enumerate(self.rungs):
                if rung.handle == handle and rung.state == "placed":
                    filled = self._handle_qty.get(handle, _ZERO)
                    rest = (
                        port.round_quantity(self.symbol, rung.quantity - filled) if again else _ZERO
                    )
                    if rest > 0:  # a day order expired: its rest goes at the next session
                        rung.quantity, rung.state, rung.handle = rest, "pending", None
                        self._again(port, f"level{i}")
                        self._place_makers(port)
                    else:
                        rung.state = "filled" if filled else "dead"

    @property
    def average_price(self) -> Decimal:
        """Quantity-weighted average price of the filled levels."""
        return self.avg_entry


# --------------------------------------------------------------------------- grid executor

_MAX_LEVEL_REJECTS = 3


class GridLevel:
    """One level of a :class:`GridExecutor`; ``state`` is a :class:`LevelState`.  ``rejects``
    counts the refusals of its entry in a row (a would-cross refusal does not count, an order
    the venue took starts the count again); at ``_MAX_LEVEL_REJECTS`` the level is given up.
    ``close_size`` is the size of its working take profit, which may be one piece of what the
    level holds."""

    __slots__ = (
        "close_handle", "close_price", "close_size", "entry_price", "filled", "index",
        "open_handle", "pnl", "price", "quantity", "rejects", "round_trips", "state",
    )  # fmt: skip

    def __init__(self, index: int, price: Decimal, close_price: Decimal, quantity: Decimal) -> None:
        self.index = index
        self.price = price
        self.close_price = close_price
        self.quantity = quantity
        self.state = LevelState.NOT_ACTIVE
        self.open_handle: Handle | None = None
        self.close_handle: Handle | None = None
        self.close_size = _ZERO
        self.filled = _ZERO
        self.entry_price = _ZERO
        self.pnl = _ZERO  # gross PnL of the completed round trips
        self.round_trips = 0
        self.rejects = 0


class GridExecutor(Executor):
    """A range grid with a take-profit order per level (Hummingbot's GridExecutor).

    ``levels`` is the list of :class:`GridLevel`; ``round_trips`` counts completed levels (entry
    and take-profit both filled).  A completed level re-arms when ``recycle`` is true."""

    kind = "grid"

    def __init__(self, config: GridConfig, executor_id: str = "", controller_id: str = "") -> None:
        super().__init__(config, executor_id, controller_id)
        self.levels: list[GridLevel] = []
        self._by_handle: dict[Handle, GridLevel] = {}

    def _start(self, port: ExecutorPort) -> None:
        cfg: GridConfig = self.config
        count = cfg.levels
        if count is None:
            count = int((cfg.end_price / cfg.start_price - _ONE) / cfg.min_spread) + 1  # type: ignore[operator]
            if count < 2:
                self._fail(port, "min_spread leaves fewer than two levels in the range")
                return
        spacing = (cfg.end_price - cfg.start_price) / (count - 1)
        buy = self.side is Side.BUY
        prices = [
            port.round_price(self.symbol, cfg.start_price + spacing * i, self.side)
            for i in range(count)
        ]
        if any(b <= a for a, b in zip(prices, prices[1:], strict=False)):
            self._fail(port, "grid levels collapse on the tick ladder; use fewer levels")
            return
        for i, price in enumerate(prices):
            if cfg.take_profit is not None:
                raw = price * (_ONE + cfg.take_profit * (1 if buy else -1))
            elif buy:
                raw = prices[i + 1] if i + 1 < count else price + spacing
            else:
                raw = prices[i - 1] if i > 0 else price - spacing
            close = port.round_price(self.symbol, raw, self.exit_side)
            if cfg.quantity_per_level is not None:
                quantity = cfg.quantity_per_level
            elif cfg.amount_unit == "quote":
                quantity = cfg.total_amount / count / price  # type: ignore[operator]
            else:
                quantity = cfg.total_amount / count  # type: ignore[operator]
            quantity = port.round_quantity(self.symbol, quantity)
            if quantity <= 0 or close <= 0 or (close <= price if buy else close >= price):
                self._fail(port, f"grid level {i} at {price} has no usable size or take profit")
                return
            self.levels.append(GridLevel(i, price, close, quantity))
        if self._broker and cfg.stop_price is not None:  # judged like any watched stop
            total = sum((level.quantity for level in self.levels), _ZERO)
            spec = {"kind": "stop", "trigger": cfg.stop_price}
            self._watch(port, "stop", spec, total, cfg.stop_price)
        self._manage(port)

    @property
    def round_trips(self) -> int:
        return sum(level.round_trips for level in self.levels)

    def level_states(self) -> list[str]:
        return [level.state.value for level in self.levels]

    def _update(self, port: ExecutorPort) -> None:
        cfg: GridConfig = self.config
        last = port.price(self.symbol)
        # on a broker the stop price is a watched level (:meth:`_check_watched`)
        if not self._broker and last is not None and cfg.stop_price is not None:
            hit = last <= cfg.stop_price if self.side is Side.BUY else last >= cfg.stop_price
            if hit:
                self._shutdown(port, CloseType.STOP_LOSS, f"close {last} through {cfg.stop_price}")
                return
        if cfg.time_limit is not None and self.bars >= cfg.time_limit:
            self._shutdown(port, CloseType.TIME_LIMIT)
            return
        self._manage(port)

    def _in_bounds(self, level: GridLevel, last: Decimal) -> bool:
        bounds = self.config.activation_bounds
        return bounds is None or abs(level.price - last) / last <= bounds

    def _resume(self, port: ExecutorPort) -> None:
        super()._resume(port)
        if self.status is Status.RUNNING:
            self._manage(port)

    def _manage(self, port: ExecutorPort) -> None:
        last = port.price(self.symbol)
        if last is None:
            return
        ready = port.opens_at(self.symbol, "limit")
        if ready is not None:  # the levels and take profits go when the session takes orders
            self._wake_at(port, ready)
            return
        buy = self.side is Side.BUY
        for level in self.levels:  # a filled level whose take profit is not on the book yet
            if level.state is LevelState.OPEN_ORDER_FILLED:
                self._place_close(port, level)
        placed = 0
        for level in self.levels:
            if level.state is not LevelState.OPEN_ORDER_PLACED:
                continue
            if not self._in_bounds(level, last) and not level.filled:
                self._cancel(port, level.open_handle)
                level.state, level.open_handle = LevelState.NOT_ACTIVE, None
            else:
                placed += 1
        candidates = [
            level
            for level in self.levels
            if level.state is LevelState.NOT_ACTIVE
            and level.rejects < _MAX_LEVEL_REJECTS
            and (level.price < last if buy else level.price > last)
            and self._in_bounds(level, last)
            and not self._waits(port, f"level{level.index}")
        ]
        candidates.sort(key=lambda level: abs(last - level.price))
        chosen = candidates[: max(0, self.config.max_open_orders - placed)]
        if chosen and self._entries_wait(port):  # the kill switch is armed
            return
        for level in chosen:
            ready = port.opens_at(self.symbol, "limit", level.price)
            if ready is not None:  # outside the day's price band: the next session's band
                self._hold(port, f"level{level.index}", ready)
                continue
            handle = self._send(
                port,
                "level",
                self.side,
                level.quantity,
                "limit",
                limit=level.price,
                post_only=self.config.post_only,
            )
            if handle is None:
                self._level_refused(port, level, port.last_error or "not sent")
                continue
            level.open_handle = handle
            level.state = LevelState.OPEN_ORDER_PLACED
            self._by_handle[handle] = level

    def _level_refused(self, port: ExecutorPort, level: GridLevel, reason: str) -> None:
        """The entry of ``level`` was refused: it is sent again (on a venue that refuses what it
        cannot fill yet after 1, 2, 4, ... up to 60 seconds) until ``_MAX_LEVEL_REJECTS``
        refusals in a row, when the level is given up and that is logged."""
        level.rejects += 1
        if level.rejects >= _MAX_LEVEL_REJECTS:
            self._note(
                "warning",
                f"grid {self.id}: level {level.index} at {level.price} is given up after "
                f"{level.rejects} refusals in a row ({reason})",
            )
        elif self._broker:
            self._backoff(port, f"level{level.index}")

    def _place_close(self, port: ExecutorPort, level: GridLevel) -> None:
        """Send the take profit of a filled level, sized to what the venue takes now
        (:meth:`ExecutorPort.exit_room`: settled shares, one order's worth): a level that waits
        (unsettled shares, a kill switch, a session without orders, a target outside today's
        band) sends nothing until then, and a refused one goes again 1, 2, 4, ... up to 60
        seconds later."""
        key = f"tp{level.index}"
        if self._broker and self.status is not Status.RUNNING:
            return  # a stopping grid's close sells what a level still bought
        if self._waits(port, key):
            return
        quantity = port.round_quantity(self.symbol, level.filled) or level.filled
        room = port.exit_room(
            self.symbol, self.exit_side, quantity, "limit", None, level.close_price
        )
        if room is not None and room.quantity < quantity:
            size = port.round_quantity(self.symbol, room.quantity)
            if size <= 0:
                self._hold(port, key, room.ready_ns)
                return
            quantity = size
        handle = self._send(
            port, "tp", self.exit_side, quantity, "limit", limit=level.close_price, reduce_only=True
        )
        if handle is None:
            self._tp_refused(port, level, port.last_error or "not sent")
            return
        level.close_handle = handle
        level.close_size = quantity
        level.state = LevelState.CLOSE_ORDER_PLACED
        self._by_handle[handle] = level

    def _tp_refused(self, port: ExecutorPort, level: GridLevel, reason: str) -> None:
        """The take profit of ``level`` was refused or ended at the venue: on a venue that
        refuses what it cannot fill yet it goes again 1, 2, 4, ... up to 60 seconds later, the
        fifth refusal in a row logged as an error."""
        if not self._broker:
            return
        if self._backoff(port, f"tp{level.index}") == _MAX_CLOSE_TRIES:
            self._note(
                "error",
                f"grid {self.id}: the take profit of level {level.index} ({level.filled} "
                f"{self.symbol} at {level.close_price}) was refused {_MAX_CLOSE_TRIES} times in a "
                f"row ({reason}); trying again, at most every {_MAX_GAP_NS // NS_PER_SECOND} s",
            )

    def _filled(
        self, port: ExecutorPort, role: str, handle: Handle, fill: ExecFill, entering: bool
    ) -> None:
        if role == "close":
            self._exit_filled(port, role)
            return
        level = self._by_handle.get(handle)
        if level is None:
            return
        if role == "level":
            level.entry_price = (level.entry_price * level.filled + fill.price * fill.quantity) / (
                level.filled + fill.quantity
            )
            level.filled += fill.quantity
            level.rejects = 0  # the venue took the order
            if self._handle_qty[handle] >= level.quantity:
                level.state = LevelState.OPEN_ORDER_FILLED
                self._place_close(port, level)
        elif role == "tp":
            level.pnl += (fill.price - level.entry_price) * fill.quantity * self.direction
            self._retry.pop(f"tp{level.index}", None)
            flat = self._handle_qty[handle] < level.filled and self._flat(port)
            if flat:
                self.held = _ZERO  # what is left cannot be sold
            if flat or self._handle_qty[handle] >= level.filled:
                level.state = LevelState.COMPLETE
                level.round_trips += 1
                if self.config.recycle:
                    level.state = LevelState.NOT_ACTIVE
                    level.open_handle = level.close_handle = None
                    level.filled = _ZERO
                elif all(lv.state is LevelState.COMPLETE for lv in self.levels):
                    self._terminate(port, CloseType.COMPLETED)
            elif self._handle_qty[handle] >= level.close_size:  # one piece: the rest goes now
                level.filled -= self._handle_qty[handle]
                level.close_handle = None
                level.state = LevelState.OPEN_ORDER_FILLED
                self._place_close(port, level)

    def _order_closed(
        self,
        port: ExecutorPort,
        role: str,
        handle: Handle,
        state: str,
        reason: str,
        *,
        as_asked: bool = False,
    ) -> None:
        level = self._by_handle.get(handle)
        if level is None:
            return
        # a day order the broker let expire goes again when the session takes it, and an order
        # cancelled by the kill switch once it is re-armed: neither is a refusal
        again = self._day_order_ended(port, handle, state)
        killed = self._kill_cancelled(port, state)
        why = reason or state
        if role == "level" and level.state is LevelState.OPEN_ORDER_PLACED:
            level.open_handle = None
            if self._handle_qty.get(handle):  # partly filled, then gone: manage what we have
                level.state = LevelState.OPEN_ORDER_FILLED
            else:
                level.state = LevelState.NOT_ACTIVE
                if state in ("rejected", "closed") and not as_asked:  # "closed": the bar engine
                    self._level_refused(port, level, why)  # only tells that it is gone
                else:  # its own terms ended it (a would-cross refusal), or the venue took it
                    if not as_asked:
                        level.rejects = 0
                    if again:
                        self._again(port, f"level{level.index}")
                    elif self._broker and not killed:
                        self._backoff(port, f"level{level.index}")
        elif role == "tp" and level.state is LevelState.CLOSE_ORDER_PLACED:
            level.close_handle = None
            level.filled -= self._handle_qty.get(handle, _ZERO)  # the rest is still to close
            level.state = LevelState.OPEN_ORDER_FILLED  # sent again by _manage
            if again:
                self._again(port, f"tp{level.index}")
            elif not killed:
                self._tp_refused(port, level, why)
        if self._broker:
            self._manage(port)  # what may go now; the rest at its time, by the alarm

    def row(self, price: Decimal | None = None) -> dict[str, object]:
        out = super().row(price)
        out["detail"] = f"levels={len(self.levels)} round_trips={self.round_trips}"
        return out


# --------------------------------------------------------------------------- orchestrator


@dataclass(frozen=True, slots=True)
class CreateExecutor:
    """Controller action: start an executor from a config (or a ready :class:`Executor`)."""

    config: Any


@dataclass(frozen=True, slots=True)
class StopExecutor:
    """Controller action: stop an executor (cancel its orders, close its position at market)."""

    executor_id: str
    close_type: CloseType = CloseType.EARLY_STOP


Action = CreateExecutor | StopExecutor

_EXECUTOR_OF: dict[type, type[Executor]] = {
    PositionConfig: PositionExecutor,
    DcaConfig: DcaExecutor,
    GridConfig: GridExecutor,
}


class ExecutorOrchestrator:
    """Owns the executors of one strategy: creates, updates and stops them, routes fills and order
    events to the executor that owns the order, and aggregates PnL and close types per
    controller."""

    def __init__(self) -> None:
        self.executors: dict[str, Executor] = {}
        self._seq: Counter[str] = Counter()
        self._last_price: dict[str, Decimal] = {}
        # the executors events go to: every active one and those that ended since the last
        # :meth:`settle` (in the order they were created), and the symbols of all of them
        self._running: dict[str, Executor] = {}
        self._symbols: dict[str, None] = {}
        self._owner: dict[Handle, Executor] = {}  # the orders of the executors settled as ended

    def create(
        self, port: ExecutorPort, config: Any, *, controller: str = "", executor_id: str = ""
    ) -> Executor:
        """Start an executor.  ``config`` is a ``PositionConfig`` / ``DcaConfig`` / ``GridConfig``
        or an :class:`Executor` instance (for example one of the runtime's)."""
        if isinstance(config, Executor):
            executor = config
        else:
            cls = _EXECUTOR_OF.get(type(config))
            if cls is None:
                raise TypeError(f"no executor for {type(config).__name__}")
            executor = cls(config)
        self._seq[executor.kind] += 1
        executor.id = executor_id or f"{executor.kind}-{self._seq[executor.kind]}"
        if executor.id in self.executors:
            raise ValueError(f"duplicate executor id {executor.id!r}")
        executor.controller_id = controller or executor.controller_id
        running = self.active()
        self.executors[executor.id] = executor
        self._running[executor.id] = executor
        self._symbols.setdefault(executor.symbol)
        executor.start(port, running)
        return executor

    def get(self, executor_id: str) -> Executor:
        return self.executors[executor_id]

    def stop(
        self, port: ExecutorPort, executor_id: str, close_type: CloseType = CloseType.EARLY_STOP
    ) -> None:
        self.executors[executor_id].stop(port, close_type)

    def stop_all(self, port: ExecutorPort, controller: str | None = None) -> None:
        for executor in self.active(controller):
            executor.stop(port)

    def active(self, controller: str | None = None) -> list[Executor]:
        return [
            e
            for e in self._running.values()
            if e.is_active and (controller is None or e.controller_id == controller)
        ]

    def running(self) -> list[Executor]:
        """The active executors and those that ended since the last :meth:`settle`."""
        return list(self._running.values())

    def settle(self) -> None:
        """Forget the executors that ended: events no longer go through them (a late fill of
        one of their orders still finds it)."""
        for executor_id, executor in list(self._running.items()):
            if not executor.is_active:
                del self._running[executor_id]
                for handle in executor.orders:
                    self._owner[handle] = executor

    def owner(self, handle: Handle) -> Executor | None:
        """The executor that sent the order ``handle``, if any."""
        found = self._owner.get(handle)
        if found is not None:
            return found
        for executor in self._running.values():
            if handle in executor.orders:
                return executor
        return None

    def finished(self, controller: str | None = None) -> list[Executor]:
        return [
            e
            for e in self.executors.values()
            if e.is_done and (controller is None or e.controller_id == controller)
        ]

    def update(self, port: ExecutorPort, *, tick: bool = False) -> None:
        for executor in list(self._running.values()):
            executor.update(port, tick=tick)
        for symbol in self._symbols:
            price = port.price(symbol)
            if price is not None:
                self._last_price[symbol] = price

    def on_fill(self, port: ExecutorPort, handle: Handle, fill: ExecFill) -> bool:
        executor = self.owner(handle)
        if executor is None:
            return False
        known = executor.on_fill(port, handle, fill)
        self._routed(executor)
        return known

    def _routed(self, executor: Executor) -> None:
        """After an event of a settled executor: a late fill reopens it, or makes it send an
        order (a filled grid level's take profit); either is followed again."""
        if executor.id in self._running:
            return
        if executor.is_active or executor.notes:  # its notes are still to be logged
            self._running = {
                k: e for k, e in self.executors.items() if k in self._running or e is executor
            }
        else:
            for handle in executor.orders:
                self._owner[handle] = executor

    def on_order(
        self,
        port: ExecutorPort,
        handle: Handle,
        state: str,
        reason: str = "",
        *,
        as_asked: bool = False,
    ) -> None:
        """Hand the end of an order to its executor (:meth:`Executor.on_order`)."""
        executor = self.owner(handle)
        if executor is not None:
            executor.on_order(port, handle, state, reason, as_asked=as_asked)
            self._routed(executor)

    def apply(
        self, port: ExecutorPort, actions: Sequence[Action], controller: str = ""
    ) -> list[Executor]:
        """Carry out a controller's actions; returns the executors it created."""
        created: list[Executor] = []
        for action in actions:
            if isinstance(action, CreateExecutor):
                created.append(self.create(port, action.config, controller=controller))
            elif isinstance(action, StopExecutor):
                self.stop(port, action.executor_id, action.close_type)
            else:
                raise TypeError(f"unknown action {action!r}")
        return created

    # -- reporting ------------------------------------------------------------------------

    def report(self, controller: str | None = None) -> Table:
        chosen = [e for e in self.executors.values() if controller in (None, e.controller_id)]
        return executor_report(chosen, prices=self._last_price)

    def close_types(self, controller: str | None = None) -> dict[str, int]:
        """Count of finished executors per close type."""
        counts = Counter(
            e.close_type.value for e in self.finished(controller) if e.close_type is not None
        )
        return dict(sorted(counts.items()))

    def summary(self, controller: str | None = None) -> dict[str, object]:
        """Aggregate PnL, volume, win rate and close-type counts (of one controller or all)."""
        chosen = [e for e in self.executors.values() if controller in (None, e.controller_id)]
        done = [e for e in chosen if e.is_done and e.close_type is not CloseType.FAILED]
        wins = [e for e in done if e.net_pnl > 0]
        losses = [e for e in done if e.net_pnl < 0]
        gross_win = sum((e.net_pnl for e in wins), _ZERO)
        gross_loss = -sum((e.net_pnl for e in losses), _ZERO)
        unreal = sum(
            (e.unrealized(self._last_price.get(e.symbol)) for e in chosen if e.is_active), _ZERO
        )
        return {
            "executors": len(chosen),
            "active": sum(e.is_active for e in chosen),
            "closed": len(done),
            "failed": sum(e.close_type is CloseType.FAILED for e in chosen),
            "net_pnl": sum((e.net_pnl for e in chosen), _ZERO),
            "unrealized_pnl": unreal,
            "fees": sum((e.fees for e in chosen), _ZERO),
            "volume": sum((e.volume for e in chosen), _ZERO),
            "win_rate": len(wins) / len(done) if done else None,
            "profit_factor": float(gross_win / gross_loss) if gross_loss else None,
            "close_types": self.close_types(controller),
        }


REPORT_COLUMNS = (
    "id", "controller", "kind", "symbol", "side", "status", "close_type", "reason", "quantity",
    "avg_entry", "avg_exit", "realized_pnl", "fees", "net_pnl", "unrealized_pnl", "return",
    "bars", "opened_ts", "closed_ts", "settlement_blocked_until", "detail", "warnings",
)  # fmt: skip


def executor_report(
    executors: ExecutorOrchestrator | Sequence[Executor],
    *,
    prices: Mapping[str, Decimal] | None = None,
) -> Table:
    """One row per executor: kind, symbol, side, status, close type (why it ended), filled
    quantity, average entry / exit, realised PnL, fees, net PnL, unrealised PnL (with ``prices``),
    return on the entry cost, bars, open / close time, the T+n date until which the exits are
    pending, a ``detail`` string and the warnings (rejected or vanished orders)."""
    if isinstance(executors, ExecutorOrchestrator):
        return executors.report()
    rows = []
    for executor in executors:
        row = executor.row(None if prices is None else prices.get(executor.symbol))
        row.setdefault("detail", "")
        rows.append(row)
    return Table.from_rows(rows, REPORT_COLUMNS, name="executors")


# --------------------------------------------------------------------------- controller API


class ControllerView:
    """What a controller sees on one step: time, prices, history, positions and its executors."""

    def __init__(
        self,
        port: ExecutorPort,
        orchestrator: ExecutorOrchestrator,
        controller: str,
        history: Callable[[str, int, str], list[Decimal]],
        symbols: Sequence[str],
    ) -> None:
        self._port = port
        self.orchestrator = orchestrator
        self.controller = controller
        self._history = history
        self.symbols = tuple(symbols)

    @property
    def ts_ns(self) -> int:
        return self._port.ts_ns

    def price(self, symbol: str) -> Decimal | None:
        return self._port.price(symbol)

    def history(self, symbol: str, n: int, field: str = "close") -> list[Decimal]:
        return self._history(symbol, n, field)

    def position(self, symbol: str) -> Decimal:
        return self._port.position(symbol)

    @property
    def active(self) -> list[Executor]:
        """This controller's running executors."""
        return self.orchestrator.active(self.controller)

    @property
    def executors(self) -> list[Executor]:
        return [
            e for e in self.orchestrator.executors.values() if e.controller_id == self.controller
        ]


class Controller(Protocol):
    """A controller turns a market view into actions; a plain callable ``view -> actions`` works
    too (its ``__name__`` is the controller id)."""

    id: str

    def update(self, view: ControllerView) -> Sequence[Action]: ...


class _CallableController:
    def __init__(self, fn: Callable[[ControllerView], Sequence[Action]], ident: str) -> None:
        self.id = ident
        self._fn = fn

    def update(self, view: ControllerView) -> Sequence[Action]:
        return self._fn(view) or ()


def as_controllers(controllers: Any) -> list[Controller]:
    """Normalise ``None`` / one controller / a list of controllers or callables."""
    if controllers is None:
        return []
    items = list(controllers) if isinstance(controllers, list | tuple) else [controllers]
    out: list[Controller] = []
    for i, item in enumerate(items):
        if hasattr(item, "update"):
            out.append(item)
        elif callable(item):
            out.append(_CallableController(item, getattr(item, "__name__", f"controller-{i}")))
        else:
            raise TypeError("controllers must have update(view) or be callables")
    ids = [c.id for c in out]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate controller ids {ids}")
    return out


# --------------------------------------------------------------------------- bar-engine port


class ContextPort:
    """:class:`ExecutorPort` on a strategy ``Context`` (one instance per bar callback).

    ``rules`` optionally maps symbols to their ``MarketRules`` or ``Rulebook`` (the same mapping
    as ``BacktestConfig.markets``) so the executors can reject a short sale up front and round to
    the venue's tick ladder and lot; ``fresh`` is the set of symbols with a new bar this step.

    :meth:`rules` returns the rules the engine applies to a ruled symbol on this bar (the
    context's order sink exposes them as ``rules_in_force``): the dated version and any stock
    status, exactly what the engine checks the orders against.  Without that (a context that is
    not the bar engine's, or a symbol the engine does not rule) a rulebook resolves to its version
    on the venue-local date of ``ts_ns``."""

    def __init__(
        self,
        ctx: Context,
        rules: Mapping[str, Any] | None = None,
        fresh: frozenset[str] = frozenset(),
    ) -> None:
        self.ctx = ctx
        self.ts_ns = ctx.ts_ns
        self.last_error = ""
        self._rules = rules or {}
        self._fresh = fresh
        self._open: set[int] | None = None
        self._in_force = getattr(getattr(ctx, "sink", None), "rules_in_force", None)

    def price(self, symbol: str) -> Decimal | None:
        return self.ctx.price(symbol)

    def is_fresh(self, symbol: str) -> bool:
        return symbol in self._fresh

    def position(self, symbol: str) -> Decimal:
        return self.ctx.portfolio.position(symbol).quantity

    def _instrument(self, symbol: str) -> Instrument:
        return self.ctx.instruments[symbol]

    def multiplier(self, symbol: str) -> Decimal:
        return self._instrument(symbol).multiplier

    def rules(self, symbol: str) -> MarketRules | None:
        source = self._rules.get(symbol)
        if source is None:
            return None
        if self._in_force is not None:
            engine = self._in_force(symbol)
            if engine is not None:
                return engine
        from vietquant.markets.rulebook import Rulebook

        if not isinstance(source, Rulebook):
            return source
        tz = source.latest.rules.calendar.tz
        return source.at(from_ns(self.ts_ns).astimezone(tz).date()).rules

    def round_price(self, symbol: str, price: Decimal, side: Side) -> Decimal:
        rules = self.rules(symbol)
        if rules is not None:
            return rules.ticks.round(price, side)
        return self.ctx.priced(symbol).round_price(price, side)

    def round_quantity(self, symbol: str, quantity: Decimal) -> Decimal:
        rules = self.rules(symbol)
        unit = self._instrument(symbol).lot_size
        if rules is None:
            return board_quantity(quantity, unit, unit, False)
        return board_quantity(quantity, unit, rules.lot_size, rules.odd_lot_allowed)

    def submit(
        self,
        symbol: str,
        side: Side,
        quantity: Decimal,
        kind: str,
        *,
        limit: Decimal | None = None,
        trigger: Decimal | None = None,
        trail: Trail | None = None,
        reduce_only: bool = False,
        post_only: bool = False,
        tif: str = "gtc",
        tag: str = "",
    ) -> int | None:
        signed = quantity if side is Side.BUY else -quantity
        try:
            order_id = self.ctx.order(
                symbol,
                signed,
                limit=limit,
                tif=tif,
                tag=tag,
                type=None if kind in ("market", "limit") else kind,
                trigger=trigger,
                trail=trail,
                post_only=post_only,
                reduce_only=reduce_only,
            )
        except ValueError as exc:
            self.last_error = str(exc)
            return None
        if not order_id:
            self.last_error = "quantity rounds to zero lots"
            return None
        if self._open is not None:
            self._open.add(order_id)
        return order_id

    def cancel(self, handle: int) -> None:
        self.ctx.cancel(handle)
        if self._open is not None:
            self._open.discard(handle)

    def modify(
        self,
        handle: int,
        *,
        price: Decimal | None = None,
        quantity: Decimal | None = None,
        trigger: Decimal | None = None,
    ) -> bool:
        return self.ctx.modify(handle, price=price, quantity=quantity, trigger=trigger)

    def link(self, kind: str, handles: Sequence[int]) -> None:
        (self.ctx.ouo if kind == "ouo" else self.ctx.oco)(*handles)

    def is_open(self, handle: int) -> bool:
        if self._open is None:
            self._open = {o.id for o in self.ctx.open_orders()}
        return handle in self._open

    def enforces_reduce_only(self, symbol: str) -> bool:
        """The bar engine trims and cancels reduce-only orders itself."""
        return True

    def holds_conditional(self, symbol: str, kind: str) -> bool:
        """The bar engine holds every conditional order, emulating those the venue lacks."""
        return True

    def bar(self, symbol: str) -> Bar | None:
        return self.ctx.bar(symbol)

    def tick(
        self, symbol: str, since_ns: int
    ) -> tuple[Decimal | None, Decimal | None, int, bool] | None:
        """The bar engine has no ticks."""
        return None

    def continuous(self, symbol: str, ts_ns: int) -> bool:
        """The bar engine judges bars only."""
        return True

    def band(self, symbol: str) -> tuple[Decimal | None, Decimal | None]:
        """The bar engine judges bars only."""
        return None, None

    def last_trade(self, symbol: str, since_ns: int) -> Decimal | None:
        """The bar engine has no trades."""
        return None

    def exit_room(
        self,
        symbol: str,
        side: Side,
        quantity: Decimal,
        kind: str,
        replacing: int | None = None,
        price: Decimal | None = None,
    ) -> ExitRoom | None:
        """The bar engine keeps an exit it cannot fill yet (unsettled shares, a locked bar)."""
        return None

    def is_day_order(self, handle: int) -> bool:
        """The bar engine keeps an executor's order until it fills or is cancelled."""
        return False

    def nets(self, symbol: str) -> bool:
        """The bar engine holds one net position per symbol."""
        return True

    def opens_at(self, symbol: str, kind: str, price: Decimal | None = None) -> int | None:
        """The bar engine keeps an order until its session can work it."""
        return None


class ExecutorStrategy(Strategy):
    """Bar strategy that runs executors for its controllers.

    ``controllers`` are objects with ``update(view) -> actions`` (or plain callables); each bar
    the executors update first, then every controller sees a :class:`ControllerView` and returns
    :class:`CreateExecutor` / :class:`StopExecutor` actions.  ``rules`` maps symbols to their
    ``MarketRules`` (the ``BacktestConfig.markets`` mapping) for up-front short-sale rejection and
    venue rounding.  After the run ``orchestrator.report()`` / :func:`executor_report` give the
    table.  Orders created by other code in the same strategy are ignored by the executors."""

    name = "executors"

    def __init__(self, controllers: Any = None, *, rules: Mapping[str, Any] | None = None) -> None:
        super().__init__()
        self.controllers = as_controllers(controllers)
        self._rules = dict(rules or {})
        self.orchestrator = ExecutorOrchestrator()
        self._hi: dict[str, int] = {}

    def on_start(self, ctx: Context) -> None:
        self.orchestrator = ExecutorOrchestrator()
        self._hi = {}

    def port(self, ctx: Context, *, advance: bool = False) -> ContextPort:
        fresh: set[str] = set()
        if advance:
            for symbol in ctx.symbols:
                hi = ctx.view(symbol, "close")[1]
                if hi != self._hi.get(symbol, 0):
                    fresh.add(symbol)
                    self._hi[symbol] = hi
        return ContextPort(ctx, self._rules, frozenset(fresh))

    def start(self, ctx: Context, config: Any, *, controller: str = "") -> Executor:
        """Start an executor directly (for hand-written strategies)."""
        return self.orchestrator.create(self.port(ctx), config, controller=controller)

    def on_bar(self, ctx: Context) -> None:
        port = self.port(ctx, advance=True)
        self.orchestrator.update(port)
        for controller in self.controllers:
            view = ControllerView(
                port,
                self.orchestrator,
                controller.id,
                lambda symbol, n, field, ctx=ctx: ctx.history(symbol, n, field),
                ctx.symbols,
            )
            self.orchestrator.apply(port, controller.update(view) or (), controller.id)

    def on_fill(self, ctx: Context, fill: Fill) -> None:
        exec_fill = ExecFill(
            fill.symbol, fill.side, fill.quantity, fill.price, fill.fee, fill.ts_ns
        )
        self.orchestrator.on_fill(self.port(ctx), fill.order_id, exec_fill)


# --------------------------------------------------------------------------- config-driven use


def _json_numbers(value: Any) -> Any:
    """JSON floats become exact ``Decimal`` (via ``str``) at the config boundary; bools stay."""
    if isinstance(value, float):
        return Decimal(str(value))
    if isinstance(value, Mapping):
        return {k: _json_numbers(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json_numbers(v) for v in value]
    return value


def executor_config(
    spec: Mapping[str, Any], symbol: str
) -> PositionConfig | DcaConfig | GridConfig:
    """Build an executor config from a JSON-style mapping, as the lab and the CLI pass them::

        {"type": "position", "side": "buy", "quantity": "100",
         "barriers": {"stop_loss": "0.02", "take_profit": "0.05", "time_limit": 10,
                      "trailing": {"activation": "0.02", "delta": "0.01"}}}
        {"type": "dca", "side": "buy", "amount_unit": "quote",
         "levels": [{"offset": "0.01", "amount": "5000000"},
                    {"offset": "0.03", "amount": "5000000"}]}
        {"type": "grid", "side": "buy", "start_price": "24000", "end_price": "26000", "levels": 5,
         "quantity_per_level": "100"}

    JSON numbers are accepted (floats become ``Decimal(str(x))``); the dataclasses
    themselves stay strict.  Unknown keys raise ``ValueError``."""
    data = _json_numbers(dict(spec))
    kind = data.pop("type", None)
    side = data.pop("side", "buy")
    try:
        if kind == "position":
            return PositionConfig(symbol, side, **data)
        if kind == "dca":
            levels = [
                level if isinstance(level, DcaLevel) else DcaLevel(**level)
                for level in data.pop("levels", ())
            ]
            return DcaConfig(symbol, side, levels, **data)
        if kind == "grid":
            return GridConfig(symbol, side, **data)
    except TypeError as exc:
        raise ValueError(f"invalid executor config: {exc}") from None
    raise ValueError(f"executor type must be 'position', 'dca' or 'grid', got {kind!r}")


class PeriodicController:
    """Start the executor described by ``spec`` on each symbol every ``every`` bars while the
    symbol has no running executor of this controller.  ``symbols`` defaults to every symbol."""

    id = "periodic"

    def __init__(
        self, spec: Mapping[str, Any], symbols: Sequence[str] | None = None, every: int = 1
    ) -> None:
        _pos_int(every, "every")
        self.spec = dict(spec)
        self.symbols = None if symbols is None else tuple(symbols)
        self.every = every
        self._bar = -1
        executor_config(self.spec, "PROBE")  # fail on a bad spec at construction

    def update(self, view: ControllerView) -> list[Action]:
        self._bar += 1
        if self._bar % self.every:
            return []
        busy = {e.symbol for e in view.active}
        actions: list[Action] = []
        for symbol in self.symbols or view.symbols:
            if symbol not in busy and view.price(symbol) is not None:
                actions.append(CreateExecutor(executor_config(self.spec, symbol)))
        return actions


class ExecutorControllerStrategy(ExecutorStrategy):
    """``executor_controller``: a :class:`PeriodicController` as a configurable bar strategy, for
    lab JSON (``{"strategy": {"name": "executor_controller", "params": {"executor": {...},
    "every": 5}}}``) once registered in the plugin table."""

    name = "executor_controller"

    def __init__(
        self,
        executor: Mapping[str, Any],
        symbols: Sequence[str] | None = None,
        every: int = 1,
        rules: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(PeriodicController(executor, symbols, every), rules=rules)
        self._params = {"executor": dict(executor), "symbols": symbols, "every": every}


__all__ = [
    "ExecutorControllerStrategy",
    "PeriodicController",
    "executor_config",
    "Action",
    "Barriers",
    "CloseType",
    "Controller",
    "ControllerView",
    "ContextPort",
    "CreateExecutor",
    "DcaConfig",
    "DcaExecutor",
    "DcaLevel",
    "ExecFill",
    "Executor",
    "ExecutorOrchestrator",
    "ExecutorPort",
    "ExecutorStrategy",
    "GridConfig",
    "GridExecutor",
    "GridLevel",
    "LevelState",
    "PositionConfig",
    "PositionExecutor",
    "Status",
    "StopExecutor",
    "as_controllers",
    "executor_report",
]
