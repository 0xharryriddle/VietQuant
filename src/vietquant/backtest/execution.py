"""Transaction-cost, slippage and bar-level execution models.

``BarExecutionModel`` decides whether and at what price an order trades inside a
single OHLCV bar.  Fill timestamps are the bar close time (``bar.ts_ns``); prices
never leave the bar's ``[low, high]`` range.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Protocol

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
from vietquant.markets.base import MarketRules

_ZERO = Decimal(0)
_BPS = Decimal(10_000)
# Parkinson range-volatility constant: sigma = ln(H/L) / (2 sqrt(ln 2)).
_PARKINSON = 2 * Decimal(2).ln().sqrt()


def _nonnegative(value: Decimal, name: str) -> Decimal:
    if not isinstance(value, Decimal) or not value.is_finite() or value < 0:
        raise ValueError(f"{name} must be a nonnegative finite Decimal")
    return value


class CostModel(Protocol):
    def fee(self, instrument: Instrument, side: Side, quantity: Decimal, price: Decimal) -> Decimal:
        """Nonnegative cash fee in the quote currency for a fill of ``quantity > 0``."""
        ...


@dataclass(frozen=True, slots=True)
class ZeroCost:
    def fee(self, instrument: Instrument, side: Side, quantity: Decimal, price: Decimal) -> Decimal:
        return _ZERO


@dataclass(frozen=True, slots=True)
class BpsCommission:
    """``bps`` of traded notional, at least ``minimum`` per fill."""

    bps: Decimal
    minimum: Decimal = _ZERO

    def __post_init__(self) -> None:
        _nonnegative(self.bps, "bps")
        _nonnegative(self.minimum, "minimum")

    def fee(self, instrument: Instrument, side: Side, quantity: Decimal, price: Decimal) -> Decimal:
        return max(instrument.notional(price, quantity) * self.bps / _BPS, self.minimum)


@dataclass(frozen=True, slots=True)
class PerUnitCommission:
    """``per_unit`` per unit of quantity, at least ``minimum`` per fill."""

    per_unit: Decimal
    minimum: Decimal = _ZERO

    def __post_init__(self) -> None:
        _nonnegative(self.per_unit, "per_unit")
        _nonnegative(self.minimum, "minimum")

    def fee(self, instrument: Instrument, side: Side, quantity: Decimal, price: Decimal) -> Decimal:
        return max(quantity * self.per_unit, self.minimum)


@dataclass(frozen=True, slots=True)
class SellTax:
    """Transaction tax of ``bps`` on the notional of sales only."""

    bps: Decimal

    def __post_init__(self) -> None:
        _nonnegative(self.bps, "bps")

    def fee(self, instrument: Instrument, side: Side, quantity: Decimal, price: Decimal) -> Decimal:
        if side is Side.BUY:
            return _ZERO
        return instrument.notional(price, quantity) * self.bps / _BPS


class CompositeCost:
    """Sum of several cost models."""

    __slots__ = ("models",)

    def __init__(self, *models: CostModel) -> None:
        self.models = models

    def fee(self, instrument: Instrument, side: Side, quantity: Decimal, price: Decimal) -> Decimal:
        return sum((m.fee(instrument, side, quantity, price) for m in self.models), _ZERO)


class MarketFees:
    """Per-symbol venue fee schedules (``MarketRules.fees``); other symbols pay ``fallback``.

    ``rules`` is read on every fill, so a mapping that resolves the rules in force on the current
    date (the engine's dated rulebooks) makes fees follow the rule version."""

    __slots__ = ("fallback", "rules")

    def __init__(self, rules: Mapping[str, MarketRules], fallback: CostModel) -> None:
        self.rules = rules
        self.fallback = fallback

    def fee(self, instrument: Instrument, side: Side, quantity: Decimal, price: Decimal) -> Decimal:
        rules = self.rules.get(instrument.symbol)
        if rules is None:
            return self.fallback.fee(instrument, side, quantity, price)
        return rules.fees.fee(side, quantity, price, instrument.multiplier)


@dataclass(frozen=True, slots=True)
class SyntheticFill(Fill):
    """A fill the venue imposes (a delisting liquidation).  Unlike an execution it may be priced
    at zero: a total loss."""

    def __post_init__(self) -> None:
        if not self.symbol:
            raise ValueError("symbol must be a non-empty string")
        if not isinstance(self.quantity, Decimal) or not self.quantity > 0:
            raise ValueError("quantity must be a positive Decimal")
        if not isinstance(self.price, Decimal) or not self.price.is_finite() or self.price < 0:
            raise ValueError("price must be a nonnegative finite Decimal")
        if not isinstance(self.fee, Decimal) or not self.fee.is_finite() or self.fee < 0:
            raise ValueError("fee must be a nonnegative finite Decimal")


class SlippageModel(Protocol):
    def adjust(
        self,
        instrument: Instrument,
        side: Side,
        quantity: Decimal,
        reference_price: Decimal,
        bar: Bar,
    ) -> Decimal:
        """Adverse execution price on the tick grid and inside ``[bar.low, bar.high]``."""
        ...


def _adverse(instrument: Instrument, side: Side, raw: Decimal, bar: Bar) -> Decimal:
    # round_price rounds buys down / sells up (passive); the adverse direction is the opposite.
    snapped = instrument.round_price(raw, side.opposite)
    return min(max(snapped, bar.low), bar.high)


@dataclass(frozen=True, slots=True)
class NoSlippage:
    def adjust(
        self,
        instrument: Instrument,
        side: Side,
        quantity: Decimal,
        reference_price: Decimal,
        bar: Bar,
    ) -> Decimal:
        return _adverse(instrument, side, reference_price, bar)


@dataclass(frozen=True, slots=True)
class FixedBpsSlippage:
    bps: Decimal

    def __post_init__(self) -> None:
        _nonnegative(self.bps, "bps")

    def adjust(
        self,
        instrument: Instrument,
        side: Side,
        quantity: Decimal,
        reference_price: Decimal,
        bar: Bar,
    ) -> Decimal:
        raw = reference_price * (1 + side.sign * self.bps / _BPS)
        return _adverse(instrument, side, raw, bar)


@dataclass(frozen=True, slots=True)
class SquareRootImpact:
    """Impact ``coefficient * sigma * sqrt(quantity / bar volume)``.

    ``sigma`` is the bar's own Parkinson range volatility; participation is capped at 1
    (a zero-volume bar counts as full participation).
    """

    coefficient: Decimal = Decimal("0.1")

    def __post_init__(self) -> None:
        _nonnegative(self.coefficient, "coefficient")

    def adjust(
        self,
        instrument: Instrument,
        side: Side,
        quantity: Decimal,
        reference_price: Decimal,
        bar: Bar,
    ) -> Decimal:
        sigma = (bar.high / bar.low).ln() / _PARKINSON
        participation = min(Decimal(1), quantity / bar.volume) if bar.volume else Decimal(1)
        impact = self.coefficient * sigma * participation.sqrt()
        return _adverse(instrument, side, reference_price * (1 + side.sign * impact), bar)


@dataclass(frozen=True, slots=True)
class BarExecutionModel:
    """Fill rules for an order against one bar.

    * Market: bar open adjusted by ``slippage`` (taker).
    * Limit buy: fills when ``low <= limit`` at ``min(open, limit)``; limit sell when
      ``high >= limit`` at ``max(open, limit)``.  Trading at the limit rather than the
      open is a maker fill.  Touching the limit counts as a fill; no slippage applies.
    * ``max_participation`` caps filled quantity at that fraction of bar volume,
      shared by all fills of the bar through ``volume_used``.
    * FOK orders fill completely or not at all.
    """

    cost: CostModel = field(default_factory=ZeroCost)
    slippage: SlippageModel = field(default_factory=NoSlippage)
    max_participation: Decimal | None = None

    def __post_init__(self) -> None:
        if self.max_participation is not None and not _ZERO < self.max_participation <= 1:
            raise ValueError("max_participation must lie in (0, 1]")

    def execute(
        self,
        order: Order,
        remaining: Decimal,
        bar: Bar,
        instrument: Instrument,
        volume_used: Decimal = _ZERO,
    ) -> Fill | None:
        if remaining <= 0:
            raise ValueError("remaining must be positive")
        quantity = self._tradable(remaining, bar, instrument, volume_used)
        if quantity == 0 or (order.tif is TimeInForce.FOK and quantity < remaining):
            return None
        quote = self._quote(order, quantity, bar, instrument)
        if quote is None:
            return None
        price, liquidity = quote
        fee = self.cost.fee(instrument, order.side, quantity, price)
        return Fill(order.id, order.symbol, order.side, quantity, price, bar.ts_ns, fee, liquidity)

    def _tradable(
        self, remaining: Decimal, bar: Bar, instrument: Instrument, volume_used: Decimal
    ) -> Decimal:
        if self.max_participation is None:
            return remaining
        room = max(bar.volume * self.max_participation - volume_used, _ZERO)
        return min(remaining, instrument.round_quantity(room))

    def _quote(
        self, order: Order, quantity: Decimal, bar: Bar, instrument: Instrument
    ) -> tuple[Decimal, Liquidity] | None:
        if order.type is OrderType.MARKET or order.type is OrderType.AT_OPEN:
            price = self.slippage.adjust(instrument, order.side, quantity, bar.open, bar)
            return price, Liquidity.TAKER
        if order.type is OrderType.AT_CLOSE:
            price = self.slippage.adjust(instrument, order.side, quantity, bar.close, bar)
            return price, Liquidity.TAKER
        limit = order.limit_price
        if order.side is Side.BUY:
            if bar.low > limit:
                return None
            return (bar.open, Liquidity.TAKER) if bar.open <= limit else (limit, Liquidity.MAKER)
        if bar.high < limit:
            return None
        return (bar.open, Liquidity.TAKER) if bar.open >= limit else (limit, Liquidity.MAKER)
