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


def board_quantity(quantity: Decimal, unit: Decimal, board: Decimal, odd_lots: bool) -> Decimal:
    """Largest tradable size not above ``|quantity|``: whole board lots of ``board`` shares; below
    one board lot, an odd lot (a multiple of ``unit``) where the venue allows odd lots, else 0."""
    size = abs(quantity)
    if size >= board:
        return (size // board) * board
    return (size // unit) * unit if odd_lots else Decimal(0)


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
    """One phase of a trading day in the venue's local time; ``end`` is exclusive, and an
    ``end`` of ``time.max`` (23:59:59.999999) stands for 24:00: the session holds the last
    instant of the day, where a bar that ends at midnight is read (one nanosecond before its
    stamp, which ``datetime`` truncates to 23:59:59.999999).  Use :meth:`contains` and
    :meth:`ends_at` rather than comparing with ``end``.
    ``book_matches`` marks a phase other than ``CONTINUOUS`` in which the order book still
    matches orders as they come, so its quotes are prices (the US closing phase, when orders
    for the closing cross are collected while the book trades on).  ``next_day`` marks a
    session the venue books on its next trade date: the evening that opens the next day of a
    market trading around the clock (Globex from 17:00 Chicago, spot FX from 17:00 New York), or
    a holiday session cleared on the next business day."""

    phase: Phase
    start: time
    end: time
    book_matches: bool = False
    next_day: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.phase, Phase):
            raise TypeError("phase must be a Phase")
        if not self.start < self.end:
            raise ValueError("session start must be before its end")

    def contains(self, clock: time) -> bool:
        """Whether the local time of day ``clock`` falls in the session (an ``end`` of
        ``time.max`` is 24:00)."""
        return self.start <= clock and (clock < self.end or self.end == time.max)

    def ends_at(self, day: date, tz: tzinfo) -> datetime:
        """The aware instant at which the session of ``day`` ends: the next midnight for an
        ``end`` of ``time.max``."""
        if self.end == time.max:
            return datetime.combine(day + timedelta(days=1), time.min, tzinfo=tz)
        return datetime.combine(day, self.end, tzinfo=tz)


#: The session of a day that trades around the clock (00:00-24:00).
_ALL_DAY = Session(Phase.CONTINUOUS, time.min, time.max)


class TradingCalendar:
    """Trading days, sessions and holidays of one venue.

    ``weekmask`` lists trading weekdays (0 = Monday).  ``holidays`` are full closures.
    ``sessions`` is the regular intraday schedule; ``special`` overrides it for given dates
    (half days, schedule changes).  An empty ``sessions`` tuple means trading all day (crypto).

    Two kinds of day: a *trading day* (:meth:`is_trading_day`, :meth:`trading_days`) has a
    session, so orders can trade on it; a *trade date* (:meth:`is_trade_date`,
    :meth:`trade_dates`) is a day on which a trading day ends, the date of its daily bar and
    settlement.  They differ only where a session is marked ``next_day``: the Globex Sunday
    evening is a trading day but not a trade date, and so is a holiday session that CME books on
    the next business day.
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
        self._rolls = any(s.next_day for s in self.regular) or any(
            s.next_day for day in self.special.values() for s in day
        )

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
            return (_ALL_DAY,)
        return self.regular

    def phase_at(self, moment: datetime) -> Phase:
        """The phase in force at an aware ``moment``."""
        if moment.tzinfo is None:
            raise ValueError("moment must be timezone-aware")
        local = moment.astimezone(self.tz)
        clock = local.time()
        for session in self.sessions(local.date()):
            # Session.contains, inlined: this runs once per bar and symbol
            if session.start <= clock and (clock < session.end or session.end == time.max):
                return session.phase
        return Phase.CLOSED

    def book_matches_at(self, moment: datetime) -> bool:
        """Whether the order book matches orders as they come at an aware ``moment``: in
        continuous trading, and in a session marked ``book_matches``."""
        if moment.tzinfo is None:
            raise ValueError("moment must be timezone-aware")
        local = moment.astimezone(self.tz)
        clock = local.time()
        for session in self.sessions(local.date()):
            if session.start <= clock and (clock < session.end or session.end == time.max):
                return session.phase is Phase.CONTINUOUS or session.book_matches
        return False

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

    @property
    def rolls_over(self) -> bool:
        """Whether some session is booked on the next trade date, so that trade dates differ
        from trading days."""
        return self._rolls

    def is_trade_date(self, day: date) -> bool:
        """Whether a trading day ends on ``day``: it has a session the venue books on ``day``
        (one not marked ``next_day``).  A daily bar is dated by its trade date, so this, not
        :meth:`is_trading_day`, says whether ``day`` has one."""
        if not self._rolls:
            return self.is_trading_day(day)
        return any(not s.next_day for s in self.sessions(day))

    def next_trade_date(self, day: date) -> date:
        """The first trade date after ``day``."""
        nxt = day + timedelta(days=1)
        for _ in range(3660):
            if self.is_trade_date(nxt):
                return nxt
            nxt += timedelta(days=1)
        raise ValueError(f"{self.name}: no trade date within ten years of {day}")

    def add_trade_dates(self, day: date, n: int) -> date:
        """The trade date ``n`` trade dates after ``day`` (settlement arithmetic: T+2 of a Friday
        on spot FX is the Tuesday, not the Monday after the Sunday session)."""
        if not self._rolls:
            return self.add_trading_days(day, n)
        if n < 0:
            raise ValueError("n must be nonnegative")
        for _ in range(n):
            day = self.next_trade_date(day)
        return day

    def trade_date_sessions(self, day: date) -> list[tuple[date, Session]]:
        """The sessions of the trading day that ends on ``day``, each with its calendar date, in
        time order: those marked ``next_day`` since the previous trade date (the Globex Sunday
        evening, a holiday's sessions), then the own sessions of ``day``.  Empty if ``day`` is not
        a trade date."""
        if not self._rolls:
            return [(day, s) for s in self.sessions(day)]
        own = [(day, s) for s in self.sessions(day) if not s.next_day]
        if not own:
            return []
        earlier: list[list[tuple[date, Session]]] = []
        back = day
        for _ in range(3660):
            back -= timedelta(days=1)
            sessions = self.sessions(back)
            rolled = [(back, s) for s in sessions if s.next_day]
            earlier.append(rolled)
            if len(rolled) < len(sessions):  # ``back`` is the previous trade date
                break
        return [pair for part in reversed(earlier) for pair in part] + own

    def trade_dates(self, start: date, end: date) -> list[date]:
        """Trade dates in ``[start, end]``: the dates of the venue's daily bars."""
        if not self._rolls:
            return self.trading_days(start, end)
        out: list[date] = []
        day = start
        while day <= end:
            if self.is_trade_date(day):
                out.append(day)
            day += timedelta(days=1)
        return out


_SNAP = {None: ROUND_HALF_EVEN, Side.BUY: ROUND_FLOOR, Side.SELL: ROUND_CEILING}
_BELOW = Decimal("1e-12")  # just under a ladder bound, where the smaller tick still applies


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
    def flat(cls, tick: Decimal | int | str) -> TickLadder:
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

    def step(self, price: Decimal, up: bool) -> Decimal:
        """The next grid price above (``up``) or below an on-grid ``price``.  At a bound the step
        up uses the tick above it and the step down the tick below it."""
        return price + self.tick(price) if up else price - self.tick(price - _BELOW)

    def shift(self, price: Decimal, ticks: Decimal | int) -> Decimal:
        """``price`` moved by ``ticks`` price steps (negative: down), each of the tick in force
        where it is taken: 3 steps down from 50,100 on HOSE is 50,000, 49,950, 49,900."""
        up, left = ticks > 0, abs(ticks)
        while left:
            at = price if up else price - _BELOW
            tick, low, high = self.steps[0][1], None, None
            for bound, size in self.steps[1:]:
                if at < bound:
                    high = bound
                    break
                low, tick = bound, size
            edge, move = high if up else low, left * tick
            if edge is None or abs(edge - price) >= move:
                return price + move if up else price - move
            left -= abs(edge - price) / tick
            price = edge
        return price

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


#: What a venue's daily price band is centred on (:attr:`MarketRules.reference_price`).
REFERENCE_PRICES = ("close", "average")


@dataclass(frozen=True, slots=True)
class MarketRules:
    """Everything a venue enforces.  Construct through a profile, not by hand.

    * ``id``: registry id such as ``"vn.hose"`` or ``"us.equity"``.
    * ``settlement_days``: securities and cash settle ``T + n`` trading days after the trade.
      ``sell_unsettled`` says whether shares bought but not yet settled may be sold.
    * ``order_types``: venue order types beyond plain market and limit (``"ATO"``, ``"ATC"``,
      ``"MOO"``, ``"MOC"``, ``"MTL"``, ...), for reference and validation.
    * ``mtl_rest_ticks``: how many ticks past its last fill the unfilled part of a market-to-limit
      order rests (above for a buy, below for a sell, never outside the daily band); 0 rests it
      at the fill price.
    * ``max_order_quantity``: largest single order, if the venue caps it.
    * ``margin``: initial margin fraction for derivatives (``None`` for cash products).
    * ``wide_band``: the wider daily band of a first listing day and of the first day back after a
      long gap (``None`` if the venue has none); ``wide_band_after_days`` is the number of missed
      trading days (by this venue's calendar) that triggers it on a return (``None``: only the
      first listing day applies).  The bar engine applies both; :meth:`limits` takes ``wide=True``.
    * ``reference_price``: the price the venue centres the daily band on: ``"close"`` (the
      previous session's closing price) or ``"average"`` (the previous session's volume-weighted
      average matched price, as on UPCoM).  The engines always take the previous close; a run
      that trades a symbol whose rules say ``"average"`` warns that its limits are approximate.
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
    mtl_rest_ticks: int = 0
    reference_price: str = "close"

    def __post_init__(self) -> None:
        if not self.id or "." not in self.id:
            raise ValueError("market id must look like 'region.venue'")
        if not self.lot_size > 0:
            raise ValueError("lot_size must be positive")
        if self.settlement_days < 0:
            raise ValueError("settlement_days must be nonnegative")
        if self.margin is not None and not Decimal(0) < self.margin <= 1:
            raise ValueError("margin must be in (0, 1]")
        if isinstance(self.mtl_rest_ticks, bool) or self.mtl_rest_ticks not in range(100):
            raise ValueError("mtl_rest_ticks must be an integer from 0 to 99")
        if self.wide_band_after_days is not None:
            if self.wide_band is None:
                raise ValueError("wide_band_after_days needs a wide_band")
            if isinstance(self.wide_band_after_days, bool) or self.wide_band_after_days < 1:
                raise ValueError("wide_band_after_days must be a positive integer")
        if self.reference_price not in REFERENCE_PRICES:
            raise ValueError(f"reference_price must be one of {', '.join(REFERENCE_PRICES)}")

    def mtl_rest_price(
        self, side: Side, price: Decimal, limits: tuple[Decimal, Decimal] | None
    ) -> Decimal:
        """Limit price of the unfilled part of a market-to-limit order last filled at ``price``:
        :attr:`mtl_rest_ticks` past it, never outside the day's ``(floor, ceiling)``.

        It never falls behind ``price``: a fill outside ``limits`` shows that the day trades on
        a wider band than the caller knows (a first trading day), so the rest stays at the fill.
        """
        if not self.mtl_rest_ticks:
            return price
        rest = self.ticks.shift(price, side.sign * self.mtl_rest_ticks)
        if limits is None:
            return rest
        if side is Side.BUY:
            return max(price, min(rest, limits[1]))
        return min(price, max(rest, limits[0]))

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
            "mtl_rest_ticks": self.mtl_rest_ticks,
            "reference_price": self.reference_price,
            "max_order_quantity": (
                None if self.max_order_quantity is None else str(self.max_order_quantity)
            ),
            "multiplier": str(self.multiplier),
            "margin": None if self.margin is None else str(self.margin),
            "notes": list(self.notes),
        }
