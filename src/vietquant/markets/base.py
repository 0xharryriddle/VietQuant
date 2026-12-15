"""Market microstructure rules: the contract every venue profile implements.

A :class:`MarketRules` describes what a venue allows, independent of any simulator: the trading
calendar and its sessions, the tick ladder, lot sizes, daily price bands, settlement cycle,
fees and taxes, and short-selling.  Backtests, simulated venues and risk checks all consult the
same object, so a strategy sees one set of rules from research to paper trading.

Everything is exact ``Decimal`` and stdlib only.  Profiles live in sibling modules
(``vn``, ``us``, ``crypto``, ``fx``, ``futures``) and register themselves by id in
:mod:`vietquant.markets`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, tzinfo
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN, Decimal
from enum import Enum

from vietquant.core.domain import Side


class Phase(Enum):
    """What the matching engine does during a session."""

    PRE_OPEN = "pre_open"  # orders accepted, nothing matches
    OPENING_AUCTION = "opening_auction"  # call auction that uncrosses at its end (ATO)
    CONTINUOUS = "continuous"  # continuous price-time matching
    BREAK = "break"  # lunch break: no orders, no matching
    CLOSING_AUCTION = "closing_auction"  # call auction that uncrosses at its end (ATC)
    POST_CLOSE = "post_close"  # after-hours trading at a fixed price (for example PLO)
    CLOSED = "closed"


@dataclass(frozen=True, slots=True)
class Session:
    """One phase of a trading day in the venue's local time; ``end`` is exclusive."""

    phase: Phase
    start: time
    end: time

    def __post_init__(self) -> None:
        if not isinstance(self.phase, Phase):
            raise TypeError("phase must be a Phase")
        if not self.start < self.end:
            raise ValueError("session start must be before its end")


class TradingCalendar:
    """Trading days, sessions and holidays of one venue.

    ``weekmask`` lists trading weekdays (0 = Monday).  ``holidays`` are full closures.
    ``sessions`` is the regular intraday schedule; ``special`` overrides it for given dates
    (half days, schedule changes).  An empty ``sessions`` tuple means trading all day (crypto).
    """

    def __init__(
        self,
        name: str,
        tz: tzinfo,
        sessions: Iterable[Session],
        *,
        weekmask: Iterable[int] = (0, 1, 2, 3, 4),
        holidays: Iterable[date] = (),
        special: Mapping[date, Iterable[Session]] | None = None,
        holiday_rule: Callable[[date], bool] | None = None,
    ) -> None:
        self.name = name
        self.tz = tz
        self.regular = tuple(sorted(sessions, key=lambda s: s.start))
        for a, b in zip(self.regular, self.regular[1:], strict=False):
            if b.start < a.end:
                raise ValueError(f"{name}: sessions overlap")
        self.weekmask = frozenset(weekmask)
        if not self.weekmask <= set(range(7)):
            raise ValueError("weekmask days must be 0..6")
        self.holidays = frozenset(holidays)
        self.special = {
            d: tuple(sorted(s, key=lambda x: x.start)) for d, s in (special or {}).items()
        }
        self._holiday_rule = holiday_rule

    def is_trading_day(self, day: date) -> bool:
        if day.weekday() not in self.weekmask or day in self.holidays:
            return False
        return not (self._holiday_rule is not None and self._holiday_rule(day))

    def sessions(self, day: date) -> tuple[Session, ...]:
        """The day's sessions (empty if closed; ``(CONTINUOUS 00:00-24:00)`` if always open)."""
        if not self.is_trading_day(day):
            return ()
        if day in self.special:
            return self.special[day]
        if not self.regular:
            return (Session(Phase.CONTINUOUS, time(0, 0), time(23, 59, 59, 999999)),)
        return self.regular

    def phase_at(self, moment: datetime) -> Phase:
        """The phase in force at an aware ``moment``."""
        if moment.tzinfo is None:
            raise ValueError("moment must be timezone-aware")
        local = moment.astimezone(self.tz)
        for session in self.sessions(local.date()):
            if session.start <= local.time() < session.end:
                return session.phase
        return Phase.CLOSED

    def next_trading_day(self, day: date) -> date:
        nxt = day + timedelta(days=1)
        for _ in range(3660):
            if self.is_trading_day(nxt):
                return nxt
            nxt += timedelta(days=1)
        raise ValueError(f"{self.name}: no trading day within ten years of {day}")

    def add_trading_days(self, day: date, n: int) -> date:
        """The trading day ``n`` trading days after ``day`` (settlement arithmetic)."""
        if n < 0:
            raise ValueError("n must be nonnegative")
        out = day
        for _ in range(n):
            out = self.next_trading_day(out)
        return out

    def trading_days(self, start: date, end: date) -> list[date]:
        """Trading days in ``[start, end]``."""
        out: list[date] = []
        day = start
        while day <= end:
            if self.is_trading_day(day):
                out.append(day)
            day += timedelta(days=1)
        return out


_SNAP = {None: ROUND_HALF_EVEN, Side.BUY: ROUND_FLOOR, Side.SELL: ROUND_CEILING}


@dataclass(frozen=True, slots=True)
class TickLadder:
    """Tick size by price: ``steps`` are ``(lower_bound, tick)`` pairs sorted by bound.

    The tick for a price is the one of the largest bound at or below it.  A single step
    ``((0, tick),)`` is a flat tick.
    """

    steps: tuple[tuple[Decimal, Decimal], ...]

    def __post_init__(self) -> None:
        if not self.steps or self.steps[0][0] != 0:
            raise ValueError("tick ladder must start at price 0")
        bounds = [b for b, _ in self.steps]
        if bounds != sorted(set(bounds)):
            raise ValueError("tick ladder bounds must be strictly increasing")
        if any(not t > 0 for _, t in self.steps):
            raise ValueError("ticks must be positive")

    @classmethod
    def flat(cls, tick: Decimal | str) -> TickLadder:
        return cls(((Decimal(0), Decimal(tick)),))

    def tick(self, price: Decimal) -> Decimal:
        steps = self.steps
        chosen = steps[0][1]
        if len(steps) == 1:
            return chosen
        for bound, tick in steps:
            if price >= bound:
                chosen = tick
            else:
                break
        return chosen

    def round(self, price: Decimal, side: Side | None = None) -> Decimal:
        """Snap to the grid: buys down, sells up (never more aggressive); ``None`` nearest."""
        tick = self.tick(price)
        return (price / tick).to_integral_value(rounding=_SNAP[side]) * tick

    def on_grid(self, price: Decimal) -> bool:
        tick = self.tick(price)
        return (price / tick) == (price / tick).to_integral_value()


@dataclass(frozen=True, slots=True)
class PriceBand:
    """Daily price limits around a reference price (``None`` fields disable a bound).

    ``pct`` is the fractional limit (0.07 = ±7%).  Floor and ceiling are rounded inward to the
    tick grid, as exchanges publish them: the ceiling down, the floor up.
    """

    pct: Decimal

    def __post_init__(self) -> None:
        if not Decimal(0) < self.pct < Decimal(1):
            raise ValueError("price band pct must be in (0, 1)")

    def limits(self, reference: Decimal, ladder: TickLadder) -> tuple[Decimal, Decimal]:
        if not reference > 0:
            raise ValueError("reference price must be positive")
        raw_ceiling = reference * (1 + self.pct)
        raw_floor = reference * (1 - self.pct)
        ceiling = (raw_ceiling / ladder.tick(raw_ceiling)).to_integral_value(
            rounding=ROUND_FLOOR
        ) * ladder.tick(raw_ceiling)
        floor = (raw_floor / ladder.tick(raw_floor)).to_integral_value(
            rounding=ROUND_CEILING
        ) * ladder.tick(raw_floor)
        return floor, ceiling


@dataclass(frozen=True, slots=True)
class FeeSchedule:
    """Venue-typical costs; brokers differ, so treat these as defaults to override.

    ``commission_bps`` applies to both sides; ``sell_tax_bps`` to sells only (for example
    Vietnam's 0.1% personal income tax on sale value); ``per_contract`` to derivatives.
    ``maker_bps``, when set, replaces ``commission_bps`` for fills that added liquidity (a
    resting limit order that was hit); ``None`` charges every fill ``commission_bps``.
    """

    commission_bps: Decimal = Decimal(0)
    sell_tax_bps: Decimal = Decimal(0)
    per_contract: Decimal = Decimal(0)
    min_commission: Decimal = Decimal(0)
    maker_bps: Decimal | None = None

    def fee(
        self,
        side: Side,
        quantity: Decimal,
        price: Decimal,
        multiplier: Decimal,
        *,
        maker: bool = False,
    ) -> Decimal:
        notional = abs(quantity) * price * multiplier
        rate = self.maker_bps if maker and self.maker_bps is not None else self.commission_bps
        commission = notional * rate / 10_000
        if rate >= 0:  # a rebate (negative rate) is paid in full, not floored by the minimum
            commission = max(commission, self.min_commission)
        tax = notional * self.sell_tax_bps / 10_000 if side is Side.SELL else Decimal(0)
        return commission + tax + abs(quantity) * self.per_contract


BASE_ORDER_TYPES = ("market", "limit")
# Conditional types a client can emulate (hold, trigger, then release a native order) on a venue
# that has no exchange-resident equivalent.
CONDITIONAL_ORDER_TYPES = (
    "STOP",
    "STOP_LIMIT",
    "MIT",
    "LIT",
    "TRAILING_STOP",
    "TRAILING_STOP_LIMIT",
)


@dataclass(frozen=True, slots=True)
class MarketRules:
    """Everything a venue enforces.  Construct through a profile, not by hand.

    * ``id``: registry id such as ``"vn.hose"`` or ``"us.equity"``.
    * ``settlement_days``: securities and cash settle ``T + n`` trading days after the trade.
      ``sell_unsettled`` says whether shares bought but not yet settled may be sold.
    * ``order_types``: venue order types beyond plain market and limit (``"ATO"``, ``"ATC"``,
      ``"MOO"``, ``"MOC"``, ``"MTL"``, ...), for reference and validation.
    * ``max_order_quantity``: largest single order, if the venue caps it.
    * ``margin``: initial margin fraction for derivatives (``None`` for cash products).
    * ``wide_band``: the wider daily band of a first listing day and of the first day back after a
      long gap (``None`` if the venue has none); ``wide_band_after_days`` is the number of missed
      trading days (by this venue's calendar) that triggers it on a return (``None``: only the
      first listing day applies).  The bar engine applies both; :meth:`limits` takes ``wide=True``.
    """

    id: str
    name: str
    currency: str
    calendar: TradingCalendar
    ticks: TickLadder
    lot_size: Decimal = Decimal(1)
    odd_lot_allowed: bool = False
    band: PriceBand | None = None
    settlement_days: int = 0
    sell_unsettled: bool = True
    allow_short: bool = True
    fees: FeeSchedule = field(default_factory=FeeSchedule)
    order_types: tuple[str, ...] = ()
    max_order_quantity: Decimal | None = None
    multiplier: Decimal = Decimal(1)
    margin: Decimal | None = None
    notes: tuple[str, ...] = ()
    wide_band: PriceBand | None = None
    wide_band_after_days: int | None = None

    def __post_init__(self) -> None:
        if not self.id or "." not in self.id:
            raise ValueError("market id must look like 'region.venue'")
        if not self.lot_size > 0:
            raise ValueError("lot_size must be positive")
        if self.settlement_days < 0:
            raise ValueError("settlement_days must be nonnegative")
        if self.margin is not None and not Decimal(0) < self.margin <= 1:
            raise ValueError("margin must be in (0, 1]")
        if self.wide_band_after_days is not None:
            if self.wide_band is None:
                raise ValueError("wide_band_after_days needs a wide_band")
            if isinstance(self.wide_band_after_days, bool) or self.wide_band_after_days < 1:
                raise ValueError("wide_band_after_days must be a positive integer")

    def limits(self, reference: Decimal, *, wide: bool = False) -> tuple[Decimal, Decimal] | None:
        """``(floor, ceiling)`` for the day, or ``None`` without a price band.

        ``wide=True`` uses :attr:`wide_band` where the venue has one."""
        band = self.wide_band if wide and self.wide_band is not None else self.band
        return None if band is None else band.limits(reference, self.ticks)

    def check_order(
        self,
        side: Side,
        quantity: Decimal,
        price: Decimal | None,
        reference: Decimal | None,
        *,
        wide: bool = False,
    ) -> str | None:
        """Why an order would be rejected, or ``None`` if the venue accepts it.

        Checks lot size, the order cap, the tick grid and the price band (the wide band when
        ``wide``).  Session and settlement checks need state and live in the engines.
        """
        if not quantity > 0:
            return "quantity must be positive"
        if not self.odd_lot_allowed and quantity % self.lot_size != 0:
            return f"quantity {quantity} is not a multiple of the lot size {self.lot_size}"
        if self.max_order_quantity is not None and quantity > self.max_order_quantity:
            return f"quantity {quantity} exceeds the venue maximum {self.max_order_quantity}"
        if price is not None:
            if not self.ticks.on_grid(price):
                return f"price {price} is not on the tick grid ({self.ticks.tick(price)})"
            band = self.wide_band if wide and self.wide_band is not None else self.band
            if reference is not None and band is not None:
                floor, ceiling = band.limits(reference, self.ticks)
                if not floor <= price <= ceiling:
                    return f"price {price} is outside the daily band [{floor}, {ceiling}]"
        return None

    def supports_order_type(self, name: str) -> bool:
        """Whether the venue natively accepts the order type ``name`` (``"market"`` / ``"limit"``
        always; ``"STOP"``, ``"MTL"``, ... only if listed in :attr:`order_types`)."""
        return name.lower() in BASE_ORDER_TYPES or name.upper() in self.order_types

    def check_order_type(self, name: str, *, emulate: bool = False) -> str | None:
        """Why ``name`` cannot be used on this venue, or ``None``.

        A conditional type (``CONDITIONAL_ORDER_TYPES``) the venue lacks is acceptable when
        ``emulate`` is true: the client holds it and releases a native order when triggered."""
        if self.supports_order_type(name):
            return None
        if emulate and name.upper() in CONDITIONAL_ORDER_TYPES:
            return None
        return f"order type {name.upper()!r} is not supported by {self.id}"

    def describe(self) -> dict[str, object]:
        """JSON-ready summary for docs, CLIs and UIs."""
        return {
            "id": self.id,
            "name": self.name,
            "currency": self.currency,
            "timezone": str(self.calendar.tz),
            "sessions": [
                {"phase": s.phase.value, "start": s.start.isoformat(), "end": s.end.isoformat()}
                for s in self.calendar.regular
            ],
            "ticks": [[str(b), str(t)] for b, t in self.ticks.steps],
            "lot_size": str(self.lot_size),
            "odd_lot_allowed": self.odd_lot_allowed,
            "band_pct": None if self.band is None else str(self.band.pct),
            "wide_band_pct": None if self.wide_band is None else str(self.wide_band.pct),
            "wide_band_after_days": self.wide_band_after_days,
            "settlement_days": self.settlement_days,
            "sell_unsettled": self.sell_unsettled,
            "allow_short": self.allow_short,
            "fees": {
                "commission_bps": str(self.fees.commission_bps),
                "sell_tax_bps": str(self.fees.sell_tax_bps),
                "per_contract": str(self.fees.per_contract),
            },
            "order_types": list(self.order_types),
            "max_order_quantity": (
                None if self.max_order_quantity is None else str(self.max_order_quantity)
            ),
            "multiplier": str(self.multiplier),
            "margin": None if self.margin is None else str(self.margin),
            "notes": list(self.notes),
        }
