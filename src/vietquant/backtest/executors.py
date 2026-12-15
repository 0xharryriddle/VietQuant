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
  are sellable; the executor stays ``RUNNING`` and reports ``settlement_blocked_until``.
* A short executor on a venue whose rules forbid short selling is rejected before any order is
  sent, with the venue's reason (``short selling not allowed on vn.hose``).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from enum import StrEnum
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol

from vietquant.backtest.strategy import Context, Strategy
from vietquant.core.domain import Fill, Instrument, Side, Trail, TrailKind, from_ns
from vietquant.tables import Table

if TYPE_CHECKING:
    from vietquant.markets.base import MarketRules

_ZERO = Decimal(0)
_ONE = Decimal(1)
_BPS = Decimal(10_000)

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


def board_quantity(quantity: Decimal, unit: Decimal, board: Decimal, odd_lots: bool) -> Decimal:
    """Largest tradable size not above ``|quantity|``: whole board lots of ``board`` shares; below
    one board lot, an odd lot (a multiple of ``unit``) where the venue allows odd lots, else 0."""
    size = abs(quantity)
    if size >= board:
        return (size // board) * board
    return (size // unit) * unit if odd_lots else _ZERO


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


class Executor:
    """Base class: bookkeeping, exit legs, shutdown.  Subclasses implement ``_start`` and
    ``_update`` and react to fills in ``_filled`` and to orders ending in ``_order_closed``."""

    kind = "executor"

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
        self._multiplier = _ONE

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
            "side": "long" if self.side is Side.BUY else "short",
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

    def start(self, port: ExecutorPort) -> None:
        if self.status is not Status.NOT_STARTED:
            raise RuntimeError(f"executor {self.id} already started")
        self.status = Status.RUNNING
        rules = port.rules(self.symbol)
        self._multiplier = port.multiplier(self.symbol)
        reason = self._reject_reason(port, rules)
        if reason:
            self._fail(port, reason)
            return
        self._start(port)

    def update(self, port: ExecutorPort, *, tick: bool = False) -> None:
        """Called after every new bar of an engine step (``tick=False``) or on a tick event."""
        if self.status is Status.TERMINATED or self.status is Status.NOT_STARTED:
            return
        if not tick:
            self._scan_closed(port)
        if self.status is Status.TERMINATED:
            return
        if not tick and port.is_fresh(self.symbol):
            self.bars += 1
        if self.status is Status.RUNNING:
            self._update(port)
        elif self.status is Status.SHUTTING_DOWN and not tick:
            self._retry_close(port)

    def on_fill(self, port: ExecutorPort, handle: Handle, fill: ExecFill) -> bool:
        role = self.orders.get(handle)
        if role is None:
            return False
        self._filled_handles.add(handle)
        self._handle_qty[handle] = self._handle_qty.get(handle, _ZERO) + fill.quantity
        self.fills.append((role, fill))
        self.fees += fill.fee
        entering = fill.side is self.side
        if entering:
            total = self.held + fill.quantity
            self.avg_entry = (self.avg_entry * self.held + fill.price * fill.quantity) / total
            self.held = total
            if self.opened_ts is None:
                self.opened_ts = fill.ts_ns
                self._fill_bar = self.bars + 1
                self._settlement(port, fill)
        else:
            closed = min(self.held, fill.quantity)
            self.realized += (
                (fill.price - self.avg_entry) * closed * self.direction * self._multiplier
            )
            done = self.exited + closed
            self.avg_exit = (self.avg_exit * self.exited + fill.price * closed) / done
            self.exited = done
            self.held -= closed
        self._filled(port, role, handle, fill, entering)
        return True

    def on_order(self, port: ExecutorPort, handle: Handle, state: str, reason: str = "") -> None:
        """An order left the book: ``state`` is ``"filled"``, ``"rejected"``, ``"canceled"``,
        ``"expired"`` or ``"closed"`` (the engine only tells that it is gone)."""
        role = self.orders.get(handle)
        if role is None or handle not in self._live:
            return
        self._live.discard(handle)
        if state != "filled" and handle not in self._filled_handles:
            text = f"{role} order {state}" + (f": {reason}" if reason else "")
            sibling = state == "canceled" and "sibling" in reason
            if not sibling and (state != "canceled" or self.status is Status.RUNNING):
                self.warnings.append(text)
            self._order_closed(port, role, handle, state, reason)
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
        self._ended(port, role, handle)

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
        self, port: ExecutorPort, role: str, handle: Handle, state: str, reason: str
    ) -> None:
        pass

    def _ended(self, port: ExecutorPort, role: str, handle: Handle) -> None:
        """Any order of this executor left the book (filled, cancelled, rejected, gone)."""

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
        if handle is not None and handle in self._live:
            self._live.discard(handle)
            port.cancel(handle)

    def _cancel_all(self, port: ExecutorPort) -> None:
        for handle in list(self._live):
            self._live.discard(handle)
            port.cancel(handle)
        self._leg.clear()
        self._leg_state.clear()

    def _scan_closed(self, port: ExecutorPort) -> None:
        for handle in list(self._live):
            if not port.is_open(handle):
                self.on_order(port, handle, "closed")
                if self.status is Status.TERMINATED:
                    return

    def _terminate(self, port: ExecutorPort, close_type: CloseType, reason: str = "") -> None:
        self._cancel_all(port)
        self.status = Status.TERMINATED
        self.close_type = close_type
        self.reason = reason or self.reason
        self.closed_ts = port.ts_ns

    def _fail(self, port: ExecutorPort, reason: str) -> None:
        self.warnings.append(reason)
        self._terminate(port, CloseType.FAILED, reason)

    def _settlement(self, port: ExecutorPort, fill: ExecFill) -> None:
        rules = port.rules(self.symbol)
        if rules is None or rules.settlement_days <= 0 or self.side is not Side.BUY:
            return
        day = from_ns(fill.ts_ns).astimezone(rules.calendar.tz).date()
        self.settlement_blocked_until = rules.calendar.add_trading_days(day, rules.settlement_days)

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

        if b.stop_loss is not None:
            trigger = level(b.stop_loss, away=False)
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
            trigger = rp(self.symbol, anchor - gap * sign, self.exit_side)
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
        levels).  Legs created together form one OUO group."""
        quantity = port.round_quantity(self.symbol, self.held)
        if quantity <= 0:
            return
        created: list[Handle] = []
        for role, spec in self._plan_legs(port, anchor, quantity).items():
            state = (spec.get("limit"), spec.get("trigger"), quantity)
            handle = self._leg.get(role)
            if handle is not None and handle in self._live:
                old = self._leg_state.get(role)
                if old == state:
                    continue
                changes: dict[str, Any] = {}
                if old is None or old[2] != quantity:
                    changes["quantity"] = quantity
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
            handle = self._send(
                port,
                role,
                self.exit_side,
                quantity,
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
        if len(created) > 1:
            port.link("ouo", created)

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
        kind = "atc" if mode == "close" else "market"
        handle = self._send(port, "time_limit", self.exit_side, quantity, kind, reduce_only=True)
        if handle is None and mode == "close":
            self._send(port, "time_limit", self.exit_side, quantity, "market", reduce_only=True)

    def _exit_filled(self, port: ExecutorPort, role: str) -> bool:
        """After an exit fill: finish when flat.  Returns True if the executor terminated."""
        if self.held > 0:
            return False
        close = self._closing_type if role == "close" else _ROLE_CLOSE.get(role)
        self._terminate(port, close or CloseType.COMPLETED)
        return True

    # -- shutdown -------------------------------------------------------------------------

    def _shutdown(self, port: ExecutorPort, close_type: CloseType, reason: str = "") -> None:
        self._cancel_all(port)
        if self.held <= 0:
            self._terminate(port, close_type, reason)
            return
        self.status = Status.SHUTTING_DOWN
        self._closing_type = close_type
        self.reason = reason or self.reason
        self._close_tries = 0
        self._retry_close(port)

    def _retry_close(self, port: ExecutorPort) -> None:
        if any(self.orders.get(h) == "close" for h in self._live):
            return
        if self._close_tries >= _MAX_CLOSE_TRIES:
            self._fail(port, "close order could not be placed")
            return
        self._close_tries += 1
        quantity = port.round_quantity(self.symbol, self.held)
        if quantity <= 0:
            self._terminate(port, self._closing_type or CloseType.EARLY_STOP)
            return
        self._send(port, "close", self.exit_side, quantity, "market", reduce_only=True)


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
        self._entry = handle
        self._anchor: Decimal | None = None

    def _update(self, port: ExecutorPort) -> None:
        cfg: PositionConfig = self.config
        timeout = cfg.entry_timeout
        if (
            timeout is not None
            and self._entry in self._live
            and self.bars >= timeout
            and self.status is Status.RUNNING
        ):
            self._cancel(port, self._entry)
            self.warnings.append(f"entry cancelled after {timeout} bars")
            if self.held == 0:
                self._terminate(port, CloseType.ENTRY_TIMEOUT)
                return
        self._check_time_limit(port, self._fill_bar, self.opened_ts)

    def _filled(
        self, port: ExecutorPort, role: str, handle: Handle, fill: ExecFill, entering: bool
    ) -> None:
        if entering:
            if self._anchor is None:
                self._anchor = fill.price
            if self._barriers().any:
                self._sync_exits(port, self._anchor)
            return
        self._exit_filled(port, role)

    def _order_closed(
        self, port: ExecutorPort, role: str, handle: Handle, state: str, reason: str
    ) -> None:
        if role == "entry":
            if self.held == 0 and self.status is Status.RUNNING:
                self._fail(port, reason or f"entry order {state}")
        elif role == "close":
            pass  # _retry_close places it again on the next bar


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
        last = port.price(self.symbol)
        for rung in self.rungs:
            inside = self._in_bounds(rung, last)
            if rung.state == "pending" and inside:
                rung.handle = self._send(
                    port, "level", self.side, rung.quantity, "limit", limit=rung.price
                )
                rung.state = "placed" if rung.handle is not None else "dead"
            elif rung.state == "placed" and not inside and not self._handle_qty.get(rung.handle):
                self._cancel(port, rung.handle)
                rung.state, rung.handle = "pending", None

    def _update(self, port: ExecutorPort) -> None:
        last = port.price(self.symbol)
        if self.config.mode == "maker":
            self._place_makers(port)
        elif last is not None:
            for rung in self.rungs:
                crossed = last <= rung.price if self.side is Side.BUY else last >= rung.price
                if rung.state == "pending" and crossed and self._in_bounds(rung, last):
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
            for rung in self.rungs:
                if rung.handle == handle and self._handle_qty[handle] >= rung.quantity:
                    rung.state = "filled"
            if self._barriers().any:
                self._sync_exits(port, self.avg_entry)
            return
        self._exit_filled(port, role)

    def _order_closed(
        self, port: ExecutorPort, role: str, handle: Handle, state: str, reason: str
    ) -> None:
        if role == "level":
            for rung in self.rungs:
                if rung.handle == handle and rung.state == "placed":
                    rung.state = "filled" if self._handle_qty.get(handle) else "dead"

    @property
    def average_price(self) -> Decimal:
        """Quantity-weighted average price of the filled levels."""
        return self.avg_entry


# --------------------------------------------------------------------------- grid executor

_MAX_LEVEL_REJECTS = 3


class GridLevel:
    """One level of a :class:`GridExecutor`; ``state`` is a :class:`LevelState`."""

    __slots__ = (
        "close_handle", "close_price", "entry_price", "filled", "index", "open_handle", "pnl",
        "price", "quantity", "rejects", "round_trips", "state",
    )  # fmt: skip

    def __init__(self, index: int, price: Decimal, close_price: Decimal, quantity: Decimal) -> None:
        self.index = index
        self.price = price
        self.close_price = close_price
        self.quantity = quantity
        self.state = LevelState.NOT_ACTIVE
        self.open_handle: Handle | None = None
        self.close_handle: Handle | None = None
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
        self._manage(port)

    @property
    def round_trips(self) -> int:
        return sum(level.round_trips for level in self.levels)

    def level_states(self) -> list[str]:
        return [level.state.value for level in self.levels]

    def _update(self, port: ExecutorPort) -> None:
        cfg: GridConfig = self.config
        last = port.price(self.symbol)
        if last is not None and cfg.stop_price is not None:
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

    def _manage(self, port: ExecutorPort) -> None:
        last = port.price(self.symbol)
        if last is None:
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
        ]
        candidates.sort(key=lambda level: abs(last - level.price))
        for level in candidates[: max(0, self.config.max_open_orders - placed)]:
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
                level.rejects += 1
                continue
            level.open_handle = handle
            level.state = LevelState.OPEN_ORDER_PLACED
            self._by_handle[handle] = level

    def _place_close(self, port: ExecutorPort, level: GridLevel) -> None:
        quantity = port.round_quantity(self.symbol, level.filled) or level.filled
        handle = self._send(
            port, "tp", self.exit_side, quantity, "limit", limit=level.close_price, reduce_only=True
        )
        if handle is None:
            level.rejects += 1
            return
        level.close_handle = handle
        level.state = LevelState.CLOSE_ORDER_PLACED
        self._by_handle[handle] = level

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
            if self._handle_qty[handle] >= level.quantity:
                level.state = LevelState.OPEN_ORDER_FILLED
                self._place_close(port, level)
        elif role == "tp":
            level.pnl += (fill.price - level.entry_price) * fill.quantity * self.direction
            if self._handle_qty[handle] >= level.filled:
                level.state = LevelState.COMPLETE
                level.round_trips += 1
                if self.config.recycle:
                    level.state = LevelState.NOT_ACTIVE
                    level.open_handle = level.close_handle = None
                    level.filled = _ZERO
                elif all(lv.state is LevelState.COMPLETE for lv in self.levels):
                    self._terminate(port, CloseType.COMPLETED)

    def _order_closed(
        self, port: ExecutorPort, role: str, handle: Handle, state: str, reason: str
    ) -> None:
        level = self._by_handle.get(handle)
        if level is None:
            return
        if role == "level" and level.state is LevelState.OPEN_ORDER_PLACED:
            level.open_handle = None
            if self._handle_qty.get(handle):  # partly filled, then gone: manage what we have
                level.state = LevelState.OPEN_ORDER_FILLED
            else:
                level.state = LevelState.NOT_ACTIVE
                level.rejects += 1
        elif role == "tp" and level.state is LevelState.CLOSE_ORDER_PLACED:
            level.close_handle = None
            level.state = LevelState.OPEN_ORDER_FILLED  # retried by _manage on the next update
            level.rejects += 1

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
        self.executors[executor.id] = executor
        executor.start(port)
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
            for e in self.executors.values()
            if e.is_active and (controller is None or e.controller_id == controller)
        ]

    def finished(self, controller: str | None = None) -> list[Executor]:
        return [
            e
            for e in self.executors.values()
            if e.is_done and (controller is None or e.controller_id == controller)
        ]

    def update(self, port: ExecutorPort, *, tick: bool = False) -> None:
        for executor in list(self.executors.values()):
            executor.update(port, tick=tick)
            price = port.price(executor.symbol)
            if price is not None:
                self._last_price[executor.symbol] = price

    def on_fill(self, port: ExecutorPort, handle: Handle, fill: ExecFill) -> bool:
        for executor in self.executors.values():
            if handle in executor.orders:
                return executor.on_fill(port, handle, fill)
        return False

    def on_order(self, port: ExecutorPort, handle: Handle, state: str, reason: str = "") -> None:
        for executor in self.executors.values():
            if handle in executor.orders:
                executor.on_order(port, handle, state, reason)
                return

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

    ``rules`` optionally maps symbols to their ``MarketRules`` (the same mapping as
    ``BacktestConfig.markets``) so the executors can reject a short sale up front and round to the
    venue's tick ladder and lot; ``fresh`` is the set of symbols with a new bar this step."""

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
        from vietquant.markets.rulebook import Rulebook, latest_rules

        return latest_rules(source) if isinstance(source, Rulebook) else source

    def round_price(self, symbol: str, price: Decimal, side: Side) -> Decimal:
        rules = self.rules(symbol)
        if rules is not None:
            return rules.ticks.round(price, side)
        return self._instrument(symbol).round_price(price, side)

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
