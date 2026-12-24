"""Conditional and contingent order logic shared by the bar engine and the runtime venue.

Everything here is pure (no I/O, no clock): the bar engine (:mod:`vietquant.backtest.engine`) and
the simulated venue's bar path (:mod:`vietquant.runtime.venues.sim`) feed it the same bars and
orders and get the same decisions, which is what makes bar-engine/runtime parity hold for stops,
trailing stops and brackets.

Semantics (bar data; ``O H L C`` are the bar's prices)
------------------------------------------------------

* **Eligibility.** An order, or a child released by a parent fill, is first eligible at the next
  bar of its symbol after the bar in which it was created or released.
* **Stops.** A sell stop triggers on a bar with ``L <= stop``, a buy stop with ``H >= stop``.
  Market-if-touched is the mirror (sell MIT: ``H >= trigger``; buy MIT: ``L <= trigger``).
* **Gap rule.** If the open is already beyond the trigger (sell stop: ``O <= stop``; buy stop:
  ``O >= stop``) the triggered market order fills at the open, otherwise at the trigger price
  (then the slippage model applies and the price is clamped to ``[L, H]`` and snapped adversely
  to the tick ladder by the execution model).
* **Stop-limit / LIT.** On trigger the order becomes a limit at ``limit_price``.  It fills on the
  trigger bar only if marketable at the trigger point (``O`` on a gap, else the trigger): a sell
  fills at that point when it is at or above the limit, a buy when at or below it.  Otherwise it
  rests as an ordinary limit from the next bar.
* **Trailing stop** (sell side; mirror for buys).  The level is
  ``max(previous level, highest completed high - offset)`` with the offset absolute, in basis
  points of the extreme or in price steps of the venue's tick ladder (the instrument's tick
  without venue rules), snapped to that ladder by :func:`stop_level`.  It uses completed
  bars only and is checked against the *next* bar with the gap rule; ``trail_update="intrabar"``
  also ratchets with the current bar's high after the first check.  An optional activation price
  starts trailing once a completed bar's high reaches it.  The extreme starts at the reference
  price known when the stop was created or released (the last close, or the parent's fill price).
  A released child also folds in the rest of its release bar: a fill at the bar's open precedes
  the bar's range, so that high (low) is available to the live stop.
* **Intrabar policy** decides which of several linked exits (an OCO/OUO group: a bracket's stop
  and target) acts first when more than one could act in the same bar.  ``pessimistic`` (default)
  picks the outcome worse for the position, the stop, unless the open already crossed the other
  level, in which case that level fills at the open; ``ohlc`` walks O-H-L-C, ``olhc`` O-L-H-C and
  ``nearest`` visits the extreme nearer to the open first.
* **Contingency.** OCO cancels siblings when any member fills (even partially); OUO reduces the
  siblings by the filled quantity (cancelling at zero); an OTO child, and so a bracket's exits,
  is released when its parent is fully filled (``release="on_partial"``: sized to the parent's
  filled quantity after every fill).  A parent that ends partly filled releases its children for
  the filled quantity, one that ends unfilled cancels them.  Exit children never exceed the open
  position (they are reduce-only).
* **Venue realities.** A venue without a native conditional type has the order *emulated*: held
  client-side (``EMULATED``), triggered locally and released (``RELEASED``) as the venue's native
  order (a limit for limit-type orders, market-to-limit where listed, else market) after
  ``stop_latency_bars`` more bars.  A triggered sell of shares that are not yet settled (T+n)
  waits instead of being rejected, a bar locked at the floor fills no sells and one locked at the
  ceiling no buys (the trigger itself is still recorded).
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, field, replace
from decimal import Decimal
from typing import Generic, TypeVar

from vietquant.core.domain import (
    Bar,
    Contingency,
    ContingencyKind,
    Instrument,
    Liquidity,
    Order,
    OrderStatus,
    OrderType,
    Side,
    Trail,
    TrailKind,
)

T = TypeVar("T")
K = TypeVar("K", bound=Hashable)

_ZERO = Decimal(0)
_BPS = Decimal(10_000)

INTRABAR_POLICIES = ("pessimistic", "ohlc", "olhc", "nearest")
TRAIL_UPDATES = ("completed", "intrabar")

PLAIN_TYPES = frozenset({OrderType.MARKET, OrderType.LIMIT, OrderType.AT_OPEN, OrderType.AT_CLOSE})
STOP_TYPES = frozenset({OrderType.STOP, OrderType.STOP_LIMIT})
TOUCH_TYPES = frozenset({OrderType.MIT, OrderType.LIT})
TRAILING_TYPES = frozenset({OrderType.TRAILING_STOP, OrderType.TRAILING_STOP_LIMIT})
CONDITIONAL_TYPES = STOP_TYPES | TOUCH_TYPES | TRAILING_TYPES
LIMIT_AFTER_TRIGGER = frozenset(
    {OrderType.STOP_LIMIT, OrderType.LIT, OrderType.TRAILING_STOP_LIMIT}
)

_VENUE_NAMES = {
    OrderType.STOP: "STOP",
    OrderType.STOP_LIMIT: "STOP_LIMIT",
    OrderType.MIT: "MIT",
    OrderType.LIT: "LIT",
    OrderType.TRAILING_STOP: "TRAILING_STOP",
    OrderType.TRAILING_STOP_LIMIT: "TRAILING_STOP_LIMIT",
    OrderType.MTL: "MTL",
    OrderType.PLO: "PLO",
}


def venue_name(kind: OrderType) -> str | None:
    """The name the venue rules (``MarketRules.order_types``) use for ``kind``, if it has one."""
    return _VENUE_NAMES.get(kind)


def is_conditional(kind: OrderType) -> bool:
    return kind in CONDITIONAL_TYPES


# ---------------------------------------------------------------------------- order extras


@dataclass(frozen=True, slots=True)
class BasketLink:
    """Membership of a combo / basket order: ``size`` legs share ``group_id``.  With
    ``all_or_none`` every leg must be fillable on the same bar or none fills."""

    group_id: str
    size: int
    all_or_none: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.group_id, str) or not self.group_id:
            raise ValueError("basket group_id must be a nonempty string")
        if isinstance(self.size, bool) or not isinstance(self.size, int) or self.size < 1:
            raise ValueError("basket size must be a positive integer")


@dataclass(frozen=True, slots=True)
class OrderSpec:
    """Everything beyond type / limit / TIF that an order sink needs to create an order.

    ``venue_type`` names a venue-specific type the order maps from (``"MOK"`` / ``"MAK"``: a
    market-or-kill / market-and-cancel order is a market order with FOK / IOC semantics) which a
    ruled symbol must list.  ``wait_bars`` delays eligibility by that many further bars of the
    symbol after release (a time stop).  ``basket`` makes the order one leg of a combo order."""

    trigger_price: Decimal | None = None
    trail: Trail | None = None
    post_only: bool = False
    reduce_only: bool = False
    expire_ts_ns: int | None = None
    contingency: Contingency | None = None
    venue_type: str | None = None
    wait_bars: int = 0
    basket: BasketLink | None = None

    def __post_init__(self) -> None:
        if isinstance(self.wait_bars, bool) or not isinstance(self.wait_bars, int):
            raise ValueError("wait_bars must be a nonnegative integer")
        if self.wait_bars < 0:
            raise ValueError("wait_bars must be a nonnegative integer")
        if self.basket is not None and not isinstance(self.basket, BasketLink):
            raise ValueError("basket must be a BasketLink")

    @property
    def is_default(self) -> bool:
        return self == _DEFAULT_SPEC

    @property
    def is_plain_leg(self) -> bool:
        """True if nothing but the basket link is set: the leg is a plain order."""
        return replace(self, basket=None).is_default


_DEFAULT_SPEC = OrderSpec()


# ---------------------------------------------------------------------------- triggers


@dataclass(frozen=True, slots=True)
class Hit:
    """A trigger found on a bar: ``point`` is the open on a gap, else the trigger level."""

    point: Decimal
    gap: bool


def stop_hit(side: Side, level: Decimal, bar: Bar) -> Hit | None:
    """Adverse trigger: sell stop ``low <= level``, buy stop ``high >= level``."""
    if side is Side.SELL:
        if bar.low > level:
            return None
        gap = bar.open <= level
    else:
        if bar.high < level:
            return None
        gap = bar.open >= level
    return Hit(bar.open if gap else level, gap)


def touch_hit(side: Side, level: Decimal, bar: Bar) -> Hit | None:
    """Favourable trigger (MIT / LIT): sell ``high >= level``, buy ``low <= level``."""
    if side is Side.SELL:
        if bar.high < level:
            return None
        gap = bar.open >= level
    else:
        if bar.low > level:
            return None
        gap = bar.open <= level
    return Hit(bar.open if gap else level, gap)


# ---------------------------------------------------------------------------- trailing


@dataclass(slots=True)
class CondState:
    """Running state of a trailing stop: the favourable extreme of completed bars and the level."""

    extreme: Decimal | None = None
    level: Decimal | None = None
    active: bool = False


def stop_level(
    side: Side, raw: Decimal, instrument: Instrument, *guarded: Decimal | None
) -> Decimal:
    """The trigger of a stop on the price grid: a sell stop is rounded up and a buy stop down, but
    not onto or past a ``guarded`` price (the entry, the last price, the extreme of a trail) that
    ``raw`` leaves room to.  With a tick of 100, a sell stop 3% below 2,900 (2,813) is 2,800: at
    2,900 it would sell although the price has not moved."""
    level = instrument.round_price(raw, side)
    for price in guarded:
        if price is not None and (raw < price <= level or raw > price >= level):
            return instrument.round_price(raw, side.opposite)
    return level


def trail_level(
    side: Side,
    trail: Trail,
    extreme: Decimal,
    instrument: Instrument,
    previous: Decimal | None = None,
) -> Decimal:
    """Stop level for ``extreme``: ``extreme -/+ offset`` on the price grid (:func:`stop_level`),
    never loosened relative to ``previous``."""
    if trail.kind is TrailKind.TICKS:
        raw = instrument.shift_price(extreme, side.sign * trail.offset)
    else:
        bps = trail.kind is TrailKind.BPS
        raw = extreme + side.sign * (extreme * trail.offset / _BPS if bps else trail.offset)
    level = stop_level(side, raw, instrument, extreme)
    if previous is None:
        return level
    return max(previous, level) if side is Side.SELL else min(previous, level)


def _reached(side: Side, activation: Decimal, high: Decimal, low: Decimal) -> bool:
    return high >= activation if side is Side.SELL else low <= activation


def init_trail(
    order: Order, state: CondState, instrument: Instrument, reference: Decimal | None
) -> None:
    """Start a trailing stop from ``reference`` (the last close at creation, or the parent's fill
    price on release).  With an activation price it stays inactive until a completed bar reaches
    it (a reference already past it activates at once)."""
    trail = order.trail
    assert trail is not None
    state.extreme = state.level = None
    state.active = False
    if reference is None:
        state.active = trail.activation is None
        return
    if trail.activation is None or _reached(order.side, trail.activation, reference, reference):
        state.active = True
        state.extreme = reference
        state.level = trail_level(order.side, trail, reference, instrument)


def update_trail(order: Order, state: CondState, bar: Bar, instrument: Instrument) -> None:
    """Fold a completed ``bar`` into the trailing state (call after the bar was checked)."""
    trail = order.trail
    assert trail is not None
    favourable = bar.high if order.side is Side.SELL else bar.low
    if not state.active:
        if trail.activation is None or _reached(order.side, trail.activation, bar.high, bar.low):
            state.active = True
            state.extreme = favourable
        else:
            return
    elif state.extreme is None:
        state.extreme = favourable
    else:
        state.extreme = (
            max(state.extreme, favourable)
            if order.side is Side.SELL
            else min(state.extreme, favourable)
        )
    state.level = trail_level(order.side, trail, state.extreme, instrument, state.level)


def price_hit(side: Side, level: Decimal, price: Decimal, *, stop: bool) -> bool:
    """Tick path: whether ``price`` reaches ``level``.  A stop is adverse (sell
    ``price <= level``, buy ``price >= level``), a touch (MIT / LIT) favourable."""
    if stop:
        return price <= level if side is Side.SELL else price >= level
    return price >= level if side is Side.SELL else price <= level


def trail_tick(
    side: Side, trail: Trail, state: CondState, price: Decimal, instrument: Instrument
) -> bool:
    """Tick path of a trailing stop: it activates once ``price`` reaches the activation price,
    then ``price`` is folded into the extreme and the level (``state``); returns whether
    ``price`` reached the level."""
    if not state.active:
        if trail.activation is not None and not _reached(side, trail.activation, price, price):
            return False
        state.active = True
    sell = side is Side.SELL
    extreme = state.extreme
    state.extreme = price if extreme is None else (max if sell else min)(extreme, price)
    state.level = trail_level(side, trail, state.extreme, instrument, state.level)
    return price_hit(side, state.level, price, stop=True)


# ---------------------------------------------------------------------------- intrabar path


def _path(bar: Bar, policy: str) -> tuple[Decimal, Decimal, Decimal, Decimal]:
    if policy == "olhc":
        return bar.open, bar.low, bar.high, bar.close
    if policy == "nearest" and bar.open - bar.low < bar.high - bar.open:
        return bar.open, bar.low, bar.high, bar.close
    return bar.open, bar.high, bar.low, bar.close


def _touch_time(path: Sequence[Decimal], level: Decimal, up: bool) -> tuple[int, Decimal] | None:
    """First instant along ``path`` at which the price is at or beyond ``level`` in the direction
    ``up``: ``(-1, 0)`` if the open already is, else ``(segment, fraction)``."""
    first = path[0]
    if (first >= level) if up else (first <= level):
        return (-1, _ZERO)
    for k in range(len(path) - 1):
        a, b = path[k], path[k + 1]
        if up and b >= level > a:
            return (k, (level - a) / (b - a))
        if not up and b <= level < a:
            return (k, (a - level) / (a - b))
    return None


def _trigger_spec(w: Order, state: CondState | None) -> tuple[Decimal, bool, int] | None:
    """``(level, up, role)`` of the price the order waits for; ``role`` 0 = adverse (stop),
    1 = favourable (limit / touch).  ``None`` for orders that act at the open."""
    kind = w.type
    sell = w.side is Side.SELL
    if kind is OrderType.LIMIT:
        assert w.limit_price is not None
        return (w.limit_price, sell, 1)
    if kind in STOP_TYPES:
        assert w.trigger_price is not None
        return (w.trigger_price, not sell, 0)
    if kind in TOUCH_TYPES:
        assert w.trigger_price is not None
        return (w.trigger_price, sell, 1)
    if kind in TRAILING_TYPES:
        if state is None or state.level is None or not state.active:
            return (_ZERO, False, 0)  # never touched
        return (state.level, not sell, 0)
    return None


def intrabar_rank(
    w: Order, state: CondState | None, bar: Bar, policy: str
) -> tuple[int, Decimal | int, int]:
    """Sort key: orders of one linked group act in ascending key order within a bar."""
    spec = _trigger_spec(w, state)
    if spec is None:  # market-type orders act at the open (at-close orders at the end)
        return (-1, _ZERO, 0) if w.type is not OrderType.AT_CLOSE else (9, _ZERO, 0)
    level, up, role = spec
    time = _touch_time(_path(bar, policy), level, up)
    if policy == "pessimistic":
        if time is None:
            return (2, 0, role)
        return (0 if time[0] < 0 else 1, 0, role)
    if time is None:
        return (9, 0, role)
    return (time[0], time[1], role)


def sequence(
    items: Sequence[T],
    base_key: Callable[[T], tuple],
    group_of: Callable[[T], str | None],
    group_key: Callable[[T], tuple],
) -> list[T]:
    """``items`` by ``base_key``; the members of each linked group keep their slots among
    themselves but are reordered by ``group_key`` (the intrabar rank)."""
    out = sorted(items, key=base_key)
    slots: dict[str, list[int]] = {}
    for i, item in enumerate(out):
        group = group_of(item)
        if group is not None:
            slots.setdefault(group, []).append(i)
    for indices in slots.values():
        if len(indices) > 1:
            members = sorted((out[i] for i in indices), key=group_key)
            for i, member in zip(indices, members, strict=True):
                out[i] = member
    return out


def group_id(order: Order) -> str | None:
    """The OCO/OUO group an order belongs to (OTO links alone do not make a group)."""
    c = order.contingency
    return c.group_id if c is not None and c.kind is not ContingencyKind.OTO else None


# ---------------------------------------------------------------------------- bar planning


@dataclass(frozen=True, slots=True)
class BarPolicy:
    """Engine-wide switches of the bar model."""

    intrabar: str = "pessimistic"
    trail_update: str = "completed"
    stop_latency_bars: int = 0

    def __post_init__(self) -> None:
        if self.intrabar not in INTRABAR_POLICIES:
            raise ValueError(f"intrabar must be one of {list(INTRABAR_POLICIES)}")
        if self.trail_update not in TRAIL_UPDATES:
            raise ValueError(f"trail_update must be one of {list(TRAIL_UPDATES)}")
        if (
            isinstance(self.stop_latency_bars, bool)
            or not isinstance(self.stop_latency_bars, int)
            or self.stop_latency_bars < 0
        ):
            raise ValueError("stop_latency_bars must be a nonnegative integer")


@dataclass(slots=True)
class BarOrder:
    """Mutable bar-level state of one working order (an engine ticket or a venue order).

    ``order`` is the order as submitted (and modified); ``work`` is the plain order it has turned
    into once triggered (a market or limit order) or after a market-to-limit fill."""

    order: Order
    emulated: bool = False
    work: Order | None = None
    cond: CondState = field(default_factory=CondState)
    triggered: bool = False
    arrived: bool = False
    wait_bars: int = 0
    pending_release: str = ""
    settle_blocked: bool = False

    @property
    def effective(self) -> Order:
        return self.work or self.order


Note = tuple[OrderStatus, str]


@dataclass(frozen=True, slots=True)
class Plan:
    """What to do with an order on one bar.

    ``skip``: nothing happens (notes may still need logging); ``cancel``: end the order in
    ``terminal`` with ``reason``; ``fill``: execute ``order`` for at most ``quantity`` through the
    execution model, quoting from ``reference`` (market-type; slippage applies) or ``fixed``."""

    action: str
    order: Order | None = None
    quantity: Decimal = _ZERO
    reference: Decimal | None = None
    fixed: tuple[Decimal, Liquidity] | None = None
    terminal: OrderStatus = OrderStatus.CANCELLED
    reason: str = ""
    notes: tuple[Note, ...] = ()


def _plain(w: Order, kind: OrderType, limit: Decimal | None) -> Order:
    return replace(w, type=kind, limit_price=limit, trigger_price=None, trail=None)


def _hit(bo: BarOrder, w: Order, bar: Bar, instrument: Instrument, policy: BarPolicy) -> Hit | None:
    kind = w.type
    if kind in TRAILING_TYPES:
        state = bo.cond
        if not state.active:
            return None
        hit = None if state.level is None else stop_hit(w.side, state.level, bar)
        if hit is None and policy.trail_update == "intrabar" and w.trail is not None:
            favourable = bar.high if w.side is Side.SELL else bar.low
            extreme = state.extreme
            if extreme is None:
                extreme = favourable
            else:
                extreme = (
                    max(extreme, favourable) if w.side is Side.SELL else min(extreme, favourable)
                )
            level = trail_level(w.side, w.trail, extreme, instrument, state.level)
            hit = stop_hit(w.side, level, bar)
            if hit is not None:
                state.extreme, state.level = extreme, level
        return hit
    assert w.trigger_price is not None
    return (stop_hit if kind in STOP_TYPES else touch_hit)(w.side, w.trigger_price, bar)


def _resolve(
    bo: BarOrder, w: Order, bar: Bar, instrument: Instrument, policy: BarPolicy
) -> tuple[Order, Hit, Decimal | None, bool, Decimal | None] | None:
    """On a trigger: ``(plain order, hit, limit, marketable, level)``; ``None`` if not triggered."""
    hit = _hit(bo, w, bar, instrument, policy)
    if hit is None:
        return None
    level = bo.cond.level if w.type in TRAILING_TYPES else w.trigger_price
    if w.type not in LIMIT_AFTER_TRIGGER:
        return _plain(w, OrderType.MARKET, None), hit, None, True, level
    if w.type is OrderType.TRAILING_STOP_LIMIT:
        assert w.trail is not None and level is not None
        away = w.trail.limit_offset
        raw = level - away if w.side is Side.SELL else level + away
        limit = instrument.round_price(raw, w.side)
    else:
        limit = w.limit_price
    assert limit is not None
    marketable = hit.point >= limit if w.side is Side.SELL else hit.point <= limit
    return _plain(w, OrderType.LIMIT, limit), hit, limit, marketable, level


def plan_bar(
    bo: BarOrder,
    bar: Bar,
    instrument: Instrument,
    remaining: Decimal,
    policy: BarPolicy,
    *,
    position: Decimal,
    sellable: Decimal | None,
    locked: bool,
    release_mtl: bool,
) -> Plan:
    """Decide what ``bo`` does on ``bar`` (the order is eligible and the venue is open).

    ``position`` is the signed position now; ``sellable`` the settled long quantity when the
    symbol has settlement locks (else ``None``); ``locked`` whether the bar is locked against the
    order's side; ``release_mtl`` whether an emulated market-type order is released as MTL."""
    order = bo.order
    notes: list[Note] = []
    if bo.wait_bars > 0:
        bo.wait_bars -= 1
        return Plan("skip")
    if bo.pending_release:
        notes.append((OrderStatus.RELEASED, bo.pending_release))
        bo.pending_release = ""
    w = bo.effective
    if order.post_only and not bo.arrived:
        bo.arrived = True
        assert order.limit_price is not None
        crosses = (
            bar.open <= order.limit_price
            if order.side is Side.BUY
            else bar.open >= order.limit_price
        )
        if crosses:
            return Plan(
                "cancel",
                terminal=OrderStatus.REJECTED,
                reason=(
                    f"post-only order would take liquidity (limit {order.limit_price}, "
                    f"open {bar.open})"
                ),
                notes=tuple(notes),
            )
    reference: Decimal | None = None
    fixed: tuple[Decimal, Liquidity] | None = None
    if not bo.triggered and w.type in CONDITIONAL_TYPES:
        found = _resolve(bo, w, bar, instrument, policy)
        if found is None:
            return Plan("skip", notes=tuple(notes))
        plain, hit, limit, marketable, level = found
        bo.triggered = True
        how = "gap through the level, open" if hit.gap else "level touched,"
        notes.append((OrderStatus.TRIGGERED, f"trigger {level}: {how} {hit.point}"))
        market_type = limit is None
        if bo.emulated:
            if market_type and release_mtl:
                plain = replace(plain, type=OrderType.MTL)
                native = "MTL"
            else:
                native = "market" if market_type else f"LO at {limit}"
            release = f"released as {native}"
            if policy.stop_latency_bars > 0:
                bo.work = plain
                bo.wait_bars = policy.stop_latency_bars - 1
                bo.pending_release = release + f" after {policy.stop_latency_bars} bar(s)"
                return Plan("skip", notes=tuple(notes))
            notes.append((OrderStatus.RELEASED, release))
        bo.work = w = plain
        if market_type:
            reference = hit.point
        elif marketable:
            fixed = (hit.point, Liquidity.TAKER)
        else:
            return Plan("skip", notes=tuple(notes))  # rests as a limit from the next bar
    if locked:
        return Plan("skip", notes=tuple(notes))
    quantity = remaining
    sell = order.side is Side.SELL
    if order.reduce_only:
        reducible = (
            position
            if sell and position > 0
            else (-position if not sell and position < 0 else _ZERO)
        )
        if reducible <= 0:
            return Plan(
                "cancel",
                reason="reduce-only order cancelled: no position to reduce",
                notes=tuple(notes),
            )
        quantity = min(quantity, reducible)
    exit_like = (
        order.reduce_only
        or order.type in CONDITIONAL_TYPES
        or (order.contingency is not None and order.contingency.parent_id is not None)
    )
    if exit_like and sell and position > 0 and sellable is not None:
        if sellable < quantity:  # only the settled part, in whole lots; the rest waits
            quantity = instrument.round_quantity(max(sellable, _ZERO))
            if quantity <= 0:
                bo.settle_blocked = True
                return Plan("skip", notes=tuple(notes))
    return Plan("fill", w, quantity, reference, fixed, notes=tuple(notes))


def after_fill(
    bo: BarOrder,
    price: Decimal,
    remaining: Decimal,
    rest_price: Callable[[Side, Decimal], Decimal] | None = None,
) -> tuple[Note, ...]:
    """Bookkeeping after a fill at ``price`` leaving ``remaining``: a market-to-limit order's
    remainder rests as a limit at that price, or where the venue puts it (``rest_price``, see
    :meth:`~vietquant.markets.base.MarketRules.mtl_rest_price`)."""
    w = bo.effective
    if w.type is OrderType.MTL and remaining > 0:
        rest = price if rest_price is None else rest_price(w.side, price)
        bo.work = _plain(w, OrderType.LIMIT, rest)
        return ((OrderStatus.ACCEPTED, f"market-to-limit remainder rests at {rest}"),)
    return ()


# ---------------------------------------------------------------------------- contingency


@dataclass(frozen=True, slots=True)
class Cancel(Generic[K]):
    id: K
    reason: str


@dataclass(frozen=True, slots=True)
class Reduce(Generic[K]):
    """Reduce the order's quantity (and remaining) by ``by``; cancel it at zero."""

    id: K
    by: Decimal
    reason: str


@dataclass(frozen=True, slots=True)
class Release(Generic[K]):
    """Release a held child sized to at most ``cap`` (the parent's filled quantity)."""

    id: K
    cap: Decimal
    reason: str


Action = Cancel | Reduce | Release


@dataclass(slots=True)
class _Group(Generic[K]):
    kind: ContingencyKind
    members: list[K] = field(default_factory=list)


class ContingencyManager(Generic[K]):
    """OCO / OUO / OTO bookkeeping over arbitrary order ids; returns the actions to apply.

    The manager never touches orders: the engine or venue applies the returned
    :class:`Cancel`, :class:`Reduce` and :class:`Release` actions, then reports the resulting
    terminal states back through :meth:`on_terminal`."""

    def __init__(self) -> None:
        self._groups: dict[str, _Group[K]] = {}
        self._group_of: dict[K, str] = {}
        self._children: dict[K, list[K]] = {}
        self._parent_of: dict[K, K] = {}
        self._policy: dict[K, str] = {}
        self._released: set[K] = set()
        self._done: set[K] = set()

    def register(self, order_id: K, contingency: Contingency) -> None:
        """Record a new order's links (a group membership and/or a parent)."""
        if contingency.kind is not ContingencyKind.OTO:
            group = self._groups.get(contingency.group_id)
            if group is None:
                group = self._groups[contingency.group_id] = _Group(contingency.kind)
            elif group.kind is not contingency.kind:
                raise ValueError(
                    f"group {contingency.group_id!r} is {group.kind.value}, not "
                    f"{contingency.kind.value}"
                )
            group.members.append(order_id)
            self._group_of[order_id] = contingency.group_id
        if contingency.parent_id is not None:
            parent: K = contingency.parent_id  # type: ignore[assignment]
            self._children.setdefault(parent, []).append(order_id)
            self._parent_of[order_id] = parent
            self._policy[order_id] = contingency.release

    def link(self, kind: ContingencyKind, ids: Sequence[K], group_id: str) -> None:
        """Make existing orders members of a new OCO / OUO group."""
        if kind is ContingencyKind.OTO:
            raise ValueError("link() builds OCO or OUO groups")
        if len(set(ids)) < 2:
            raise ValueError("a contingency group needs at least two distinct orders")
        if group_id in self._groups:
            raise ValueError(f"group {group_id!r} already exists")
        for order_id in ids:
            if order_id in self._group_of:
                raise ValueError(f"order {order_id!r} already belongs to a contingency group")
        self._groups[group_id] = _Group(kind, list(ids))
        for order_id in ids:
            self._group_of[order_id] = group_id

    def is_child(self, order_id: K) -> bool:
        return order_id in self._parent_of

    def is_held(self, order_id: K) -> bool:
        return order_id in self._parent_of and order_id not in self._released

    def parent(self, order_id: K) -> K | None:
        return self._parent_of.get(order_id)

    def siblings(self, order_id: K) -> list[K]:
        group = self._groups.get(self._group_of.get(order_id, ""))
        return [] if group is None else [m for m in group.members if m != order_id]

    def on_fill(
        self,
        order_id: K,
        quantity: Decimal,
        filled_total: Decimal,
        full: bool,
        *,
        reduce_only: bool = False,
    ) -> list:
        """Actions after ``order_id`` filled ``quantity`` (``filled_total`` so far; ``full`` when
        it is completely filled): sibling effects, then releases of its held children."""
        actions: list = []
        # An exit that already started closing a partial entry must not leave the entry
        # working: it could refill after the stop or the whole exit group has ended.
        parent = self._parent_of.get(order_id)
        if reduce_only and parent is not None and parent not in self._done:
            actions.append(Cancel(parent, f"exit {order_id} filled; cancel remaining entry"))
        gid = self._group_of.get(order_id)
        if gid is not None:
            group = self._groups[gid]
            others = [m for m in group.members if m != order_id and m not in self._done]
            if group.kind is ContingencyKind.OCO:
                actions += [Cancel(m, f"OCO sibling {order_id} filled") for m in others]
            else:
                actions += [Reduce(m, quantity, f"OUO sibling {order_id} filled") for m in others]
        for child in self._children.get(order_id, ()):
            if child in self._done:
                continue
            if full or self._policy[child] == "on_partial":
                actions.append(
                    Release(child, filled_total, f"parent {order_id} filled {filled_total}")
                )
                self._released.add(child)
        return actions

    def on_terminal(self, order_id: K, status: str, filled_total: Decimal) -> list:
        """Actions after an order ended in ``status``: its still-held children are released for
        the filled quantity, or cancelled if nothing filled."""
        self._done.add(order_id)
        actions: list = []
        for child in self._children.get(order_id, ()):
            if child in self._released or child in self._done:
                continue
            if filled_total > 0:
                actions.append(
                    Release(
                        child,
                        filled_total,
                        f"parent {order_id} {status} with {filled_total} filled",
                    )
                )
                self._released.add(child)
            else:
                actions.append(Cancel(child, f"parent {order_id} {status} before any fill"))
        return actions

    def forget(self, order_id: K) -> None:
        """Drop everything kept about an order that has ended (a venue that forgets its old
        orders).  Orders still open keep their links to each other; to them it looks as it did:
        an ended sibling, or a parent that has released its children, gets no action."""
        self._done.discard(order_id)
        self._released.discard(order_id)
        self._policy.pop(order_id, None)
        gid = self._group_of.pop(order_id, None)
        if gid is not None:
            members = self._groups[gid].members
            members.remove(order_id)
            if not members:
                del self._groups[gid]
        parent = self._parent_of.pop(order_id, None)
        if parent is not None:
            children = self._children[parent]
            children.remove(order_id)
            if not children:
                del self._children[parent]
        for child in self._children.pop(order_id, ()):
            del self._parent_of[child]
