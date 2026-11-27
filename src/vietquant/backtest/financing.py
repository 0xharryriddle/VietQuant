"""Financing and cash-settlement primitives shared by the bar engine and the runtime ledger.

Everything here is exact :class:`~decimal.Decimal` arithmetic and has no engine dependency.

* :class:`RateSeries` is a step function ``date -> rate`` (an annual rate, or a per-interval
  funding rate).  A bare number is a constant series.
* :func:`accrual` is ``amount * apr * days / basis``; the day count basis is 360 or 365 and
  ``days`` counts **calendar** days (weekends and holidays accrue).
* :class:`Financing` bundles margin-loan interest on negative cash, interest on positive cash,
  per-symbol short borrow fees, short availability (locate) and perpetual funding.
* :class:`CashSettlement` and :class:`SettlementLedger` model T+n sale proceeds and an optional
  cash advance against them (see ``docs/financing.md``).

The rate sources are user inputs, never claims about a broker.
"""

from __future__ import annotations

import bisect
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import Any

_ZERO = Decimal(0)
_ONE = Decimal(1)
DAY_COUNTS = (360, 365)
NS_PER_HOUR = 3_600_000_000_000


def _decimal(value: object, name: str) -> Decimal:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        out = value if isinstance(value, Decimal) else Decimal(str(value))
    except Exception:
        raise ValueError(f"{name} must be a number") from None
    if not out.is_finite():
        raise ValueError(f"{name} must be finite")
    return out


def accrual(amount: Decimal, apr: Decimal, days: int, basis: int = 365) -> Decimal:
    """Simple interest ``amount * apr * days / basis`` (``days`` calendar days)."""
    if basis not in DAY_COUNTS:
        raise ValueError(f"day count basis must be one of {DAY_COUNTS}")
    return amount * apr * days / basis


class RateSeries:
    """Step function of dates: the value of the latest point on or before the queried day, and
    ``default`` before the first point.  ``RateSeries(0.05)`` is constant."""

    __slots__ = ("_days", "_values", "default")

    def __init__(
        self, points: Mapping[date, Any] | Decimal | int | str = _ZERO, default: Any = _ZERO
    ) -> None:
        self.default = _decimal(default, "default")
        if isinstance(points, Mapping):
            rows = sorted((d, _decimal(v, "rate")) for d, v in points.items())
            if any(not isinstance(d, date) for d, _ in rows):
                raise ValueError("rate series keys must be dates")
            self._days = [d for d, _ in rows]
            self._values = [v for _, v in rows]
        else:
            self._days = []
            self._values = []
            self.default = _decimal(points, "rate")

    def at(self, day: date) -> Decimal:
        i = bisect.bisect_right(self._days, day)
        return self.default if i == 0 else self._values[i - 1]

    @property
    def is_zero(self) -> bool:
        return self.default == 0 and all(v == 0 for v in self._values)

    def __repr__(self) -> str:
        if not self._days:
            return f"RateSeries({self.default})"
        return f"RateSeries({dict(zip(self._days, self._values, strict=True))})"


def as_series(value: RateSeries | Mapping[date, Any] | Decimal | int | str) -> RateSeries:
    return value if isinstance(value, RateSeries) else RateSeries(value)


@dataclass(frozen=True, slots=True)
class FundingSchedule:
    """Perpetual-contract funding: every ``interval_hours`` (aligned to 00:00 UTC) longs pay
    ``rate * notional`` to shorts (a negative rate reverses the flow).  ``rates`` maps the exact
    settlement timestamp (ns) to its rate; any other settlement uses ``rate``."""

    rates: Mapping[int, Decimal] = field(default_factory=dict)
    rate: Decimal = _ZERO
    interval_hours: int = 8

    def __post_init__(self) -> None:
        if (
            isinstance(self.interval_hours, bool)
            or not isinstance(self.interval_hours, int)
            or not 0 < self.interval_hours <= 24
            or 24 % self.interval_hours
        ):
            raise ValueError("interval_hours must divide 24")
        object.__setattr__(self, "rate", _decimal(self.rate, "rate"))
        object.__setattr__(
            self, "rates", {int(k): _decimal(v, "rate") for k, v in self.rates.items()}
        )

    def events(self, after_ns: int, until_ns: int) -> list[tuple[int, Decimal]]:
        """Settlements ``t`` with ``after_ns < t <= until_ns`` as ``(timestamp, rate)``."""
        step = self.interval_hours * NS_PER_HOUR
        first = after_ns // step + 1
        last = until_ns // step
        return [(k * step, self.rates.get(k * step, self.rate)) for k in range(first, last + 1)]


@dataclass(frozen=True, slots=True)
class CashSettlement:
    """T+n cash settlement of sale proceeds (opt-in).

    Proceeds of a sale of settled-delivery shares stay *unsettled* until
    ``calendar.add_trading_days(trade_date, n)`` where ``n`` is ``days`` or, when ``None``, the
    venue rules' ``settlement_days``.  A buy must be funded by settled cash.  With
    ``advance_fee_apr`` set the broker advances unsettled proceeds on demand: advancing ``d``
    that settles in ``k`` calendar days costs ``d * advance_fee_apr * k / day_count`` and the
    buy is funded by ``d`` less that fee.  Only cash products (no ``rules.margin``) with
    ``n > 0`` are affected."""

    days: int | None = None
    advance_fee_apr: Decimal | None = None
    day_count: int = 365

    def __post_init__(self) -> None:
        if self.days is not None and (
            isinstance(self.days, bool) or not isinstance(self.days, int) or self.days < 0
        ):
            raise ValueError("days must be a nonnegative integer or None")
        if self.advance_fee_apr is not None:
            fee = _decimal(self.advance_fee_apr, "advance_fee_apr")
            if fee < 0:
                raise ValueError("advance_fee_apr must be nonnegative")
            object.__setattr__(self, "advance_fee_apr", fee)
        if self.day_count not in DAY_COUNTS:
            raise ValueError(f"day_count must be one of {DAY_COUNTS}")

    @property
    def advance(self) -> bool:
        return self.advance_fee_apr is not None


@dataclass(frozen=True, slots=True)
class Financing:
    """Cash-flow rates charged by the engine (all annual, accrued per calendar day).

    * ``margin_apr``: charged on negative cash (the margin loan) at ``rate(previous date)``.
    * ``cash_apr``: paid on positive cash.
    * ``borrow``: annual fee on the market value of each short position (``default_borrow`` for
      symbols not listed).
    * ``locate``: shares available to borrow per symbol over time; a sale that would leave a
      short larger than that is rejected.  Symbols not listed are unconstrained.
    * ``funding``: perpetual funding per symbol.
    """

    margin_apr: RateSeries = field(default_factory=RateSeries)
    cash_apr: RateSeries = field(default_factory=RateSeries)
    day_count: int = 365
    borrow: Mapping[str, RateSeries] = field(default_factory=dict)
    default_borrow: RateSeries = field(default_factory=RateSeries)
    locate: Mapping[str, RateSeries] = field(default_factory=dict)
    funding: Mapping[str, FundingSchedule] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.day_count not in DAY_COUNTS:
            raise ValueError(f"day_count must be one of {DAY_COUNTS}")
        object.__setattr__(self, "margin_apr", as_series(self.margin_apr))
        object.__setattr__(self, "cash_apr", as_series(self.cash_apr))
        object.__setattr__(self, "default_borrow", as_series(self.default_borrow))
        object.__setattr__(self, "borrow", {k: as_series(v) for k, v in self.borrow.items()})
        object.__setattr__(self, "locate", {k: as_series(v) for k, v in self.locate.items()})
        for series in (self.margin_apr, self.cash_apr, self.default_borrow, *self.borrow.values()):
            if series.default < 0 or any(v < 0 for v in series._values):
                raise ValueError("rates must be nonnegative")
        for symbol, schedule in self.funding.items():
            if not isinstance(schedule, FundingSchedule):
                raise ValueError(f"funding[{symbol!r}] must be a FundingSchedule")

    def borrow_rate(self, symbol: str, day: date) -> Decimal:
        return self.borrow.get(symbol, self.default_borrow).at(day)

    def shortable(self, symbol: str, day: date) -> Decimal | None:
        series = self.locate.get(symbol)
        return None if series is None else series.at(day)


@dataclass(frozen=True, slots=True)
class LedgerEntry:
    """One booked cash flow: ``amount`` is the signed effect on cash."""

    ts_ns: int
    kind: str
    amount: Decimal
    symbol: str = ""
    detail: str = ""


class SettlementLedger:
    """Unsettled sale proceeds by due key (a ``date`` in the bar engine, nanoseconds at runtime).

    ``release(now)`` drops lots due at or before ``now``.  ``plan`` / ``apply`` compute and
    book an advance: ``factor(due)`` is the fee fraction ``apr * days / basis`` of advancing a
    lot that settles at ``due``; lots are drawn earliest-due (cheapest) first and each draw
    ``d`` yields ``d * (1 - factor)`` of usable cash."""

    __slots__ = ("_lots",)

    def __init__(self) -> None:
        self._lots: list[list[Any]] = []

    def add(self, due: Any, amount: Decimal) -> None:
        if amount > 0:
            self._lots.append([due, amount])

    def release(self, now: Any) -> None:
        if self._lots:
            self._lots = [lot for lot in self._lots if lot[0] > now]

    @property
    def unsettled(self) -> Decimal:
        return sum((lot[1] for lot in self._lots), _ZERO)

    @property
    def next_due(self) -> Any | None:
        return min((lot[0] for lot in self._lots), default=None)

    def plan(
        self, need: Decimal, factor: Callable[[Any], Decimal]
    ) -> tuple[list[tuple[int, Decimal, Decimal]], Decimal]:
        """``([(lot index, drawn, fee)], uncovered)`` to fund ``need`` of usable cash."""
        draws: list[tuple[int, Decimal, Decimal]] = []
        order = sorted(range(len(self._lots)), key=lambda i: self._lots[i][0])
        for i in order:
            if need <= 0:
                break
            due, amount = self._lots[i]
            f = factor(due)
            if f >= _ONE:
                continue
            net = min(need, amount * (_ONE - f))
            drawn = net / (_ONE - f)
            if drawn > amount:  # rounding guard
                drawn = amount
            draws.append((i, drawn, drawn * f))
            need -= net
        return draws, max(need, _ZERO)

    def apply(self, draws: list[tuple[int, Decimal, Decimal]]) -> None:
        for i, drawn, _ in draws:
            self._lots[i][1] -= drawn
        self._lots = [lot for lot in self._lots if lot[1] > 0]
