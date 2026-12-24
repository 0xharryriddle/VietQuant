"""Order boards beyond the continuous book, venue faults, hedging legs and basket reports.

Everything here is pure (no I/O, no clock) and shared by the bar engine
(:mod:`vietquant.backtest.engine`) and the runtime simulated venue
(:mod:`vietquant.runtime.venues.sim`), which is what makes their parity testable.  Every feature is
opt-in; without configuration the engines behave exactly as before.

HNX PLO (post-close limit order)
    A priceless order (:attr:`~vietquant.core.domain.OrderType.PLO`) for HNX board lots.  It is
    eligible from the bar after it was entered and fills only in the post-close session at the
    day's closing price (the last tradable close of the day; on daily bars the bar's close), with
    no slippage.  ``PloBoard.participation`` optionally caps the fill at that fraction of the bar's
    volume, shared by the day's PLO orders.  A day that closed locked at the ceiling gives buys no
    counter-order, one locked at the floor gives sells none.  The order is a day order on the venue
    (cancelled at 15:00); give it ``tif="day"`` to reproduce that.  Source: SSI trading rules,
    retrieved 2026-11 (``vietquant.markets.vn.SOURCES["ssi_equity_rules"]``); the venue profile
    must list ``PLO`` (HNX only).

Negotiated (put-through) orders
    :attr:`~vietquant.core.domain.OrderType.NEGOTIATED` carries the agreed price in ``limit_price``.
    The order needs a minimum size per market (HOSE 20,000, HNX 5,000 shares, UPCoM none:
    ``vietquant.markets.vn.NEGOTIATED_MIN_QUANTITY``), a price inside the day's band quoted in 1 VND
    steps, and is refused on a stock's first listing day or its first day back after a 25+ day
    suspension.  It is matched by a counterparty model, :class:`BlockFill`: the counterparty wants
    ``discount_bps`` of the bar's open as compensation, so a buy fills only if its price is at least
    ``open * (1 + discount)`` and a sell only if it is at most ``open * (1 - discount)``; the fill
    is at the agreed price, for at most ``cap_adv`` times the bar's volume (the bar volume stands in
    for the average daily volume).  The same fee and tax model as for board trades applies; the
    trade never touches the board's prices, closing price or volume participation.

Odd-lot board
    With an :class:`OddLotBoard`, an order below the board lot on a venue that allows odd lots goes
    to a separate board: limit orders only (the VN rule), the board's tape shifted against the order
    by ``discount_bps`` (buys see higher prices, sells lower, snapped to the tick ladder adversely)
    and its own liquidity cap ``participation`` (a fraction of the bar's volume shared by the odd
    lots of that bar).  A venue without odd lots rejects such an order as before.

Venue faults
    :func:`reject_draw` is a uniform draw from ``(seed, order id, timestamp)``; an order is rejected
    by the venue when it is below ``reject_prob``.  It does not depend on call order.

Hedging OMS
    :class:`HedgeBook` keeps a long and a short leg per symbol.  A buy opens or adds to the long
    leg, a sell to the short leg; a ``reduce_only`` buy closes the short leg and a ``reduce_only``
    sell the long leg.  The portfolio's cash and equity stay the netted ledger (equity is the same
    either way); risk and margin use the gross exposure of both legs.

Baskets
    :class:`BasketReport` summarises the legs of one :class:`~vietquant.backtest.orders.BasketLink`
    group; its P&L is the mark-to-market result of the group's own fills at the final marks, net of
    fees.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from decimal import ROUND_FLOOR, Decimal
from typing import TYPE_CHECKING, Protocol

from vietquant.core.domain import (
    Bar,
    Fill,
    Instrument,
    Liquidity,
    Order,
    OrderType,
    Side,
    TimeInForce,
)

if TYPE_CHECKING:
    from vietquant.backtest.execution import BarExecutionModel
    from vietquant.markets.base import MarketRules

_ZERO = Decimal(0)
_BPS = Decimal(10_000)

OMS_MODES = ("netting", "hedging")
SPECIAL_TYPES = frozenset({OrderType.PLO, OrderType.NEGOTIATED})


def _fraction(value: Decimal | None, name: str) -> None:
    if value is not None and (
        not isinstance(value, Decimal) or not value.is_finite() or not _ZERO < value <= 1
    ):
        raise ValueError(f"{name} must be a Decimal in (0, 1] or None")


def _bps(value: Decimal, name: str) -> None:
    if not isinstance(value, Decimal) or not value.is_finite() or not _ZERO <= value < _BPS:
        raise ValueError(f"{name} must be a Decimal in [0, 10000)")


@dataclass(frozen=True, slots=True)
class BlockFill:
    """Counterparty of a negotiated order: ``discount_bps`` of compensation relative to the bar's
    open and a size cap of ``cap_adv`` times the bar's volume (``None``: unlimited)."""

    discount_bps: Decimal = _ZERO
    cap_adv: Decimal | None = None

    def __post_init__(self) -> None:
        _bps(self.discount_bps, "discount_bps")
        _fraction(self.cap_adv, "cap_adv")


@dataclass(frozen=True, slots=True)
class PloBoard:
    """HNX post-close board: ``participation`` caps a bar's PLO fills at that fraction of its
    volume (``None``: every PLO order fills in full at the closing price)."""

    participation: Decimal | None = None

    def __post_init__(self) -> None:
        _fraction(self.participation, "participation")


@dataclass(frozen=True, slots=True)
class NegotiatedBoard:
    """Put-through settings.  ``min_quantity`` maps a market id to its minimum order size and
    overrides the defaults of :data:`vietquant.markets.vn.NEGOTIATED_MIN_QUANTITY`; ``tick`` is the
    price step of negotiated prices (1 VND)."""

    block: BlockFill = field(default_factory=BlockFill)
    min_quantity: Mapping[str, Decimal] = field(default_factory=dict)
    tick: Decimal = Decimal(1)

    def __post_init__(self) -> None:
        if not isinstance(self.block, BlockFill):
            raise ValueError("block must be a BlockFill")
        if not isinstance(self.tick, Decimal) or not self.tick.is_finite() or self.tick <= 0:
            raise ValueError("tick must be a positive Decimal")
        for market, size in self.min_quantity.items():
            if not isinstance(size, Decimal) or not size.is_finite() or size <= 0:
                raise ValueError(f"min_quantity[{market!r}] must be a positive Decimal")


@dataclass(frozen=True, slots=True)
class OddLotBoard:
    """Separate odd-lot board: its tape sits ``discount_bps`` worse than the main board for the
    order and ``participation`` caps its volume per bar (``None``: unlimited)."""

    discount_bps: Decimal = _ZERO
    participation: Decimal | None = None

    def __post_init__(self) -> None:
        _bps(self.discount_bps, "discount_bps")
        _fraction(self.participation, "participation")


@dataclass(frozen=True, slots=True)
class Boards:
    """Which extra boards are on; ``None`` leaves a board off."""

    plo: PloBoard | None = None
    negotiated: NegotiatedBoard | None = None
    odd_lot: OddLotBoard | None = None

    def __post_init__(self) -> None:
        for name, kind in (
            ("plo", PloBoard),
            ("negotiated", NegotiatedBoard),
            ("odd_lot", OddLotBoard),
        ):
            value = getattr(self, name)
            if value is not None and not isinstance(value, kind):
                raise ValueError(f"{name} must be a {kind.__name__} or None")


def check_faults(reject_prob: float, oms: str) -> None:
    """Validate the venue-fault and OMS settings shared by the engine and the venue."""
    if (
        isinstance(reject_prob, bool)
        or not isinstance(reject_prob, int | float)
        or not 0.0 <= reject_prob <= 1.0
    ):
        raise ValueError("reject_prob must be a number in [0, 1]")
    if oms not in OMS_MODES:
        raise ValueError(f"oms must be one of {list(OMS_MODES)}")


def reject_draw(seed: int, order_id: int, ts_ns: int) -> float:
    """Uniform draw in ``(0, 1)`` from ``(seed, order id, timestamp)``, independent of call order"""
    digest = hashlib.blake2b(repr((seed, "reject", order_id, ts_ns)).encode(), digest_size=8)
    return (int.from_bytes(digest.digest(), "big") + 0.5) / 2.0**64


def rejected(reject_prob: float, seed: int, order_id: int, ts_ns: int) -> bool:
    """Whether the venue refuses this order (``reject_prob`` 0 never, 1 always)."""
    return reject_prob > 0.0 and reject_draw(seed, order_id, ts_ns) < reject_prob


class _Clock(Protocol):
    """The part of :class:`~vietquant.backtest.venue.SymbolClock` the boards read."""

    reference: Decimal | None
    rules: MarketRules | None
    wide: bool
    listing_day: bool
    matching_only: bool
    day_close: Decimal | None
    day_locked_up: bool
    day_locked_down: bool


class BoardRuntime:
    """The boards of one run, bound to the run's execution model."""

    def __init__(self, boards: Boards | None, exchange: BarExecutionModel) -> None:
        self.boards = boards or Boards()
        self._cost = exchange.cost
        self._odd_model = None
        odd = self.boards.odd_lot
        if odd is not None:
            self._odd_model = replace(
                exchange, max_participation=odd.participation, type_participation={}
            )

    @property
    def active(self) -> bool:
        b = self.boards
        return b.plo is not None or b.negotiated is not None or b.odd_lot is not None

    # -- routing and checks ---------------------------------------------------------------

    def min_quantity(self, rules: MarketRules) -> Decimal | None:
        board = self.boards.negotiated
        assert board is not None
        found = board.min_quantity.get(rules.id)
        if found is not None:
            return found
        from vietquant.markets.vn import NEGOTIATED_MIN_QUANTITY

        return NEGOTIATED_MIN_QUANTITY.get(rules.id)

    def is_odd(self, order: Order, rules: MarketRules | None) -> bool:
        """Whether a plain limit order goes to the odd-lot board."""
        return (
            self.boards.odd_lot is not None
            and rules is not None
            and rules.odd_lot_allowed
            and order.type is OrderType.LIMIT
            and order.quantity < rules.lot_size
        )

    def volume_key(self, order: Order, rules: MarketRules | None) -> str:
        """Key of the per-bar volume tally the order draws on (the symbol for the main board)."""
        if order.type is OrderType.PLO:
            return f"{order.symbol}#plo"
        if order.type is OrderType.NEGOTIATED:
            return f"{order.symbol}#neg"
        if self.is_odd(order, rules):
            return f"{order.symbol}#odd"
        return order.symbol

    def entry_issue(self, kind: OrderType, quantity: Decimal, rules: MarketRules | None) -> str:
        """Why an order cannot be entered at all (empty if it can), from static facts only."""
        board = self.boards
        if kind is OrderType.PLO:
            if board.plo is None:
                return "PLO orders are off: enable the PLO board (execution.plo)"
            if rules is None:
                return "PLO orders need market rules with a post-close session"
            if quantity % rules.lot_size != 0:
                return f"PLO orders are board lots only (quantity {quantity}, lot {rules.lot_size})"
        elif kind is OrderType.NEGOTIATED:
            if board.negotiated is None:
                return (
                    "negotiated orders are off: enable the negotiated board (execution.negotiated)"
                )
            if rules is None:
                return "negotiated orders need market rules"
            if self.min_quantity(rules) is None:
                return (
                    f"no negotiated minimum known for {rules.id}: "
                    "set execution.negotiated.min_quantity"
                )
        elif (
            board.odd_lot is not None
            and rules is not None
            and rules.odd_lot_allowed
            and quantity < rules.lot_size
            and kind is not OrderType.LIMIT
        ):
            return f"odd-lot orders ({quantity} < {rules.lot_size}) are limit only on {rules.id}"
        return ""

    def negotiated_issue(
        self, quantity: Decimal, price: Decimal, rules: MarketRules, clock: _Clock
    ) -> str | None:
        """First-check reasons of a negotiated order (size, listing day, step, band)."""
        board = self.boards.negotiated
        assert board is not None
        if clock.matching_only:
            return "negotiated orders are not allowed in a matching-only session"
        if clock.listing_day or clock.wide:
            return (
                "negotiated orders are not allowed on a first listing day or the first day "
                "back after a 25+ day suspension"
            )
        minimum = self.min_quantity(rules)
        if minimum is not None and quantity < minimum:
            return f"negotiated quantity {quantity} is below the {rules.id} minimum {minimum}"
        if price % board.tick != 0:
            return f"negotiated price {price} is not on the {board.tick} step"
        if clock.reference is not None:
            limits = rules.limits(clock.reference, wide=clock.wide)
            if limits is not None and not limits[0] <= price <= limits[1]:
                return f"price {price} is outside the daily band [{limits[0]}, {limits[1]}]"
        return None

    def snap_negotiated(self, price: Decimal) -> Decimal:
        """Round an agreed price to the negotiated step (passively: down to the step)."""
        board = self.boards.negotiated
        assert board is not None
        return (price / board.tick).to_integral_value(rounding=ROUND_FLOOR) * board.tick

    # -- fills ----------------------------------------------------------------------------

    def fill(
        self,
        order: Order,
        remaining: Decimal,
        bar: Bar,
        instrument: Instrument,
        clock: _Clock,
        used: Decimal,
    ) -> Fill | None:
        """Fill ``order`` on its board; ``used`` is the volume already drawn from the board's
        tally (see :meth:`volume_key`)."""
        kind = order.type
        if kind is OrderType.PLO:
            return self._plo(order, remaining, bar, instrument, clock, used)
        single = replace(instrument, lot_size=Decimal(1))  # these boards trade single shares
        if kind is OrderType.NEGOTIATED:
            return self._negotiated(order, remaining, bar, single, used)
        assert clock.rules is not None
        return self._odd(order, remaining, bar, single, used, clock.rules)

    def _sized(
        self,
        order: Order,
        remaining: Decimal,
        bar: Bar,
        instrument: Instrument,
        share: Decimal | None,
        used: Decimal,
    ) -> Decimal | None:
        quantity = remaining
        if share is not None:
            room = max(bar.volume * share - used, _ZERO)
            quantity = min(remaining, instrument.round_quantity(room))
        if quantity == 0 or (order.tif is TimeInForce.FOK and quantity < remaining):
            return None
        return quantity

    def _plo(
        self,
        order: Order,
        remaining: Decimal,
        bar: Bar,
        instrument: Instrument,
        clock: _Clock,
        used: Decimal,
    ) -> Fill | None:
        board = self.boards.plo
        assert board is not None
        price = clock.day_close
        if price is None:
            return None
        if clock.day_locked_up if order.side is Side.BUY else clock.day_locked_down:
            return None
        quantity = self._sized(order, remaining, bar, instrument, board.participation, used)
        if quantity is None:
            return None
        fee = self._cost.fee(instrument, order.side, quantity, price)
        return Fill(
            order.id, order.symbol, order.side, quantity, price, bar.ts_ns, fee, Liquidity.TAKER
        )

    def _negotiated(
        self, order: Order, remaining: Decimal, bar: Bar, instrument: Instrument, used: Decimal
    ) -> Fill | None:
        board = self.boards.negotiated
        assert board is not None and order.limit_price is not None
        price = order.limit_price
        discount = board.block.discount_bps / _BPS
        if order.side is Side.BUY:
            if price < bar.open * (1 + discount):
                return None
        elif price > bar.open * (1 - discount):
            return None
        quantity = self._sized(order, remaining, bar, instrument, board.block.cap_adv, used)
        if quantity is None:
            return None
        fee = self._cost.fee(instrument, order.side, quantity, price)
        return Fill(
            order.id, order.symbol, order.side, quantity, price, bar.ts_ns, fee, Liquidity.TAKER
        )

    def _odd(
        self,
        order: Order,
        remaining: Decimal,
        bar: Bar,
        instrument: Instrument,
        used: Decimal,
        rules: MarketRules,
    ) -> Fill | None:
        board = self.boards.odd_lot
        assert board is not None and self._odd_model is not None
        tape = bar
        if board.discount_bps:
            factor = 1 + order.side.sign * board.discount_bps / _BPS
            snap = Side.SELL if order.side is Side.BUY else Side.BUY  # adverse: round the other way

            def move(price: Decimal) -> Decimal:
                return max(rules.ticks.round(price * factor, snap), instrument.tick_size)

            tape = Bar(
                bar.symbol,
                bar.ts_ns,
                move(bar.open),
                move(bar.high),
                move(bar.low),
                move(bar.close),
                bar.volume,
            )
        return self._odd_model.execute(order, remaining, tape, instrument, used)


# --------------------------------------------------------------------------------- hedging


@dataclass(slots=True)
class Leg:
    """One side of a hedged position: size, average entry price and realized P&L."""

    quantity: Decimal = _ZERO
    price: Decimal = _ZERO
    realized: Decimal = _ZERO


class HedgeBook:
    """Long and short legs per symbol (``oms="hedging"``).  A plain buy adds to the long leg, a
    plain sell to the short leg; ``reduce_only`` closes the matching leg (a sell the long one, a
    buy the short one) and never opens one."""

    def __init__(self) -> None:
        self._legs: dict[str, tuple[Leg, Leg]] = {}

    def copy(self) -> HedgeBook:
        twin = HedgeBook()
        twin._legs = {s: (replace(a), replace(b)) for s, (a, b) in self._legs.items()}
        return twin

    def _of(self, symbol: str) -> tuple[Leg, Leg]:
        legs = self._legs.get(symbol)
        if legs is None:
            legs = self._legs[symbol] = (Leg(), Leg())
        return legs

    def legs(self, symbol: str) -> tuple[Decimal, Decimal]:
        """``(long, short)`` sizes, both nonnegative."""
        found = self._legs.get(symbol)
        return (_ZERO, _ZERO) if found is None else (found[0].quantity, found[1].quantity)

    def leg(self, symbol: str, side: Side) -> Leg:
        """The long leg for ``Side.BUY`` and the short leg for ``Side.SELL``."""
        long, short = self._of(symbol)
        return long if side is Side.BUY else short

    def gross(self, symbol: str) -> Decimal:
        long, short = self.legs(symbol)
        return long + short

    def reducible(self, symbol: str, side: Side) -> Decimal:
        """What a ``reduce_only`` order on ``side`` can close (a sell: long leg, a buy: short)."""
        long, short = self.legs(symbol)
        return long if side is Side.SELL else short

    def symbols(self) -> tuple[str, ...]:
        return tuple(sorted(s for s, (a, b) in self._legs.items() if a.quantity or b.quantity))

    def seed(self, symbol: str, quantity: Decimal, price: Decimal) -> None:
        """Start with a signed position: positive is a long leg, negative a short leg."""
        leg = self._of(symbol)[0 if quantity > 0 else 1]
        leg.quantity, leg.price = abs(quantity), price

    def flatten(self, symbol: str) -> None:
        self._legs.pop(symbol, None)

    def apply(
        self,
        symbol: str,
        side: Side,
        quantity: Decimal,
        price: Decimal,
        multiplier: Decimal,
        *,
        reduce_only: bool = False,
    ) -> None:
        long, short = self._of(symbol)
        if not reduce_only:
            leg = long if side is Side.BUY else short
            total = leg.quantity + quantity
            leg.price = (leg.quantity * leg.price + quantity * price) / total
            leg.quantity = total
            return
        leg = short if side is Side.BUY else long  # the leg being closed
        closed = min(quantity, leg.quantity)
        direction = 1 if leg is long else -1
        leg.realized += closed * (price - leg.price) * direction * multiplier
        leg.quantity -= closed
        if leg.quantity == 0:
            leg.price = _ZERO

    def unrealized(
        self, symbol: str, mark: Decimal, multiplier: Decimal
    ) -> tuple[Decimal, Decimal]:
        """Unrealized P&L of the ``(long, short)`` legs at ``mark``."""
        long, short = self._legs.get(symbol, (Leg(), Leg()))
        return (
            long.quantity * (mark - long.price) * multiplier,
            short.quantity * (short.price - mark) * multiplier,
        )

    def overlap(self, symbol: str) -> Decimal:
        """Quantity held on both sides, which the net position hides: ``2 * min(long, short)``
        is what gross exposure exceeds net exposure by."""
        long, short = self.legs(symbol)
        return 2 * min(long, short)


# ---------------------------------------------------------------------------------- baskets


@dataclass(frozen=True, slots=True)
class BasketLeg:
    """What a basket report needs of one leg: its fills as ``(signed quantity, price, fee)``."""

    order_id: int
    symbol: str
    status: str  # an ``OrderStatus`` value
    fills: tuple[tuple[Decimal, Decimal, Decimal], ...]
    multiplier: Decimal
    mark: Decimal | None


@dataclass(frozen=True, slots=True)
class BasketReport:
    """One basket: ``status`` is ``filled`` (every leg), ``partial``, ``open`` (nothing yet, all
    legs working), ``rejected`` or ``cancelled``; ``cost`` is the net cash paid for the fills
    (buys positive), ``fees`` their fees and ``pnl`` the group's combined mark-to-market result at
    the final marks, net of fees."""

    group_id: str
    order_ids: tuple[int, ...]
    symbols: tuple[str, ...]
    all_or_none: bool
    status: str
    cost: Decimal
    fees: Decimal
    pnl: Decimal

    def to_dict(self) -> dict[str, object]:
        return {
            "group_id": self.group_id,
            "order_ids": list(self.order_ids),
            "symbols": list(self.symbols),
            "all_or_none": self.all_or_none,
            "status": self.status,
            "cost": str(self.cost),
            "fees": str(self.fees),
            "pnl": str(self.pnl),
        }


def basket_report(group_id: str, all_or_none: bool, legs: Sequence[BasketLeg]) -> BasketReport:
    """Combine the legs of one basket."""
    cost = fees = pnl = _ZERO
    done = 0
    touched = False
    for leg in legs:
        touched = touched or bool(leg.fills)
        done += leg.status == "filled"
        for quantity, price, fee in leg.fills:
            cost += quantity * price * leg.multiplier
            fees += fee
            if leg.mark is not None:
                pnl += quantity * (leg.mark - price) * leg.multiplier
    pnl -= fees
    if done == len(legs):
        status = "filled"
    elif touched:
        status = "partial"
    elif any(leg.status == "rejected" for leg in legs):
        status = "rejected"
    elif any(leg.status in ("cancelled", "expired") for leg in legs):
        status = "cancelled"
    else:
        status = "open"
    return BasketReport(
        group_id,
        tuple(leg.order_id for leg in legs),
        tuple(leg.symbol for leg in legs),
        all_or_none,
        status,
        cost,
        fees,
        pnl,
    )
