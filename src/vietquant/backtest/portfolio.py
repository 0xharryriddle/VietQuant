"""Multi-asset average-cost ledger with long/short positions, flips and separate fees.

Invariants (``m`` = instrument multiplier, sums over positions):

* ``equity == cash + sum(quantity * mark * m)``
* ``equity == initial_cash + realized_pnl + unrealized_pnl - fees_paid + dividends``

``dividends`` is the net cash received from cash dividends (negative for short positions, which
pay them; zero unless the engine runs with corporate actions).

Realized P&L is gross of fees; fees reduce cash and accumulate in ``fees_paid``.
Realized P&L is booked when a fill reduces or flips a position; a flip resets the
average price to the fill price.  All arithmetic is :class:`~decimal.Decimal`
under the default context (28 significant digits), so average prices that are not
exactly representable are rounded at the 28th digit.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import ROUND_DOWN, Decimal

from vietquant.core.domain import Fill, Instrument

_ZERO = Decimal(0)


@dataclass(frozen=True, slots=True)
class Position:
    symbol: str
    quantity: Decimal = _ZERO
    avg_price: Decimal = _ZERO
    realized_pnl: Decimal = _ZERO


@dataclass(frozen=True, slots=True)
class PortfolioSnapshot:
    ts_ns: int
    cash: Decimal
    equity: Decimal
    gross_exposure: Decimal
    net_exposure: Decimal
    realized_pnl: Decimal
    unrealized_pnl: Decimal
    fees_paid: Decimal
    positions: tuple[Position, ...]


def _reduce(position: Position, delta: Decimal, price: Decimal, multiplier: Decimal) -> Position:
    """Apply a signed fill quantity to a position using average-cost accounting."""
    old = position.quantity
    new = old + delta
    if old == 0 or (old > 0) == (delta > 0):
        avg = (abs(old) * position.avg_price + abs(delta) * price) / abs(new)
        return Position(position.symbol, new, avg, position.realized_pnl)
    closed = min(abs(old), abs(delta))
    direction = 1 if old > 0 else -1
    realized = (
        position.realized_pnl + closed * (price - position.avg_price) * direction * multiplier
    )
    if new == 0:
        avg = _ZERO
    elif (new > 0) == (old > 0):
        avg = position.avg_price
    else:
        avg = price
    return Position(position.symbol, new, avg, realized)


class Portfolio:
    """Cash plus positions in instruments quoted in ``base_currency`` (no FX conversion)."""

    def __init__(
        self,
        initial_cash: Decimal,
        instruments: Mapping[str, Instrument],
        base_currency: str = "USD",
    ) -> None:
        if (
            not isinstance(initial_cash, Decimal)
            or not initial_cash.is_finite()
            or initial_cash < 0
        ):
            raise ValueError("initial_cash must be a nonnegative finite Decimal")
        foreign = sorted(s for s, i in instruments.items() if i.currency != base_currency)
        if foreign:
            raise ValueError(f"instruments not quoted in {base_currency}: {', '.join(foreign)}")
        self.initial_cash = initial_cash
        self.base_currency = base_currency
        self.cash = initial_cash
        self.fees_paid = _ZERO
        self.dividends = _ZERO
        self._instruments = dict(instruments)
        self._positions: dict[str, Position] = {}
        self._marks: dict[str, Decimal] = {}
        self._open: tuple[Position, ...] | None = None  # cache of ``positions``

    def copy(self) -> Portfolio:
        """Independent ledger for what-if fills; instruments are shared (immutable)."""
        twin = copy.copy(self)
        twin._positions = dict(self._positions)
        twin._marks = dict(self._marks)
        return twin

    def apply(self, fill: Fill) -> None:
        instrument = self._instrument(fill.symbol)
        delta = fill.signed_quantity
        self._positions[fill.symbol] = _reduce(
            self.position(fill.symbol), delta, fill.price, instrument.multiplier
        )
        self._open = None
        self._marks[fill.symbol] = fill.price
        self.cash -= delta * fill.price * instrument.multiplier + fill.fee
        self.fees_paid += fill.fee

    def credit_dividend(self, amount: Decimal) -> None:
        """Book net dividend cash (negative for a short position paying the dividend)."""
        self.cash += amount
        self.dividends += amount

    def rescale_mark(self, symbol: str, factor: Decimal) -> None:
        """Multiply the last mark by an ex-date price ``factor`` (no-op without a mark)."""
        self._instrument(symbol)
        if symbol in self._marks:
            self._marks[symbol] *= factor

    def scale_position(self, symbol: str, ratio: Decimal, price: Decimal) -> Decimal:
        """Bonus/split: multiply the holding by ``ratio``, keeping the total cost basis.

        Whole shares are kept (fractions truncated toward zero) and the fractional remainder is
        settled in cash at ``price`` against its share of the cost basis (realized P&L).  Returns
        the cash credited (negative if a short owes a fraction).
        """
        instrument = self._instrument(symbol)
        position = self.position(symbol)
        if position.quantity == 0:
            return _ZERO
        raw = position.quantity * ratio
        whole = raw.to_integral_value(rounding=ROUND_DOWN)
        fraction = raw - whole
        avg = position.avg_price / ratio
        cash = fraction * price * instrument.multiplier
        realized = position.realized_pnl + fraction * (price - avg) * instrument.multiplier
        self._positions[symbol] = Position(symbol, whole, avg if whole else _ZERO, realized)
        self._open = None
        self.cash += cash
        return cash

    def reinvest(self, symbol: str, quantity: Decimal, price: Decimal) -> None:
        """Buy from cash without fee or order (dividend reinvestment)."""
        instrument = self._instrument(symbol)
        self._positions[symbol] = _reduce(
            self.position(symbol), quantity, price, instrument.multiplier
        )
        self._open = None
        self.cash -= quantity * price * instrument.multiplier

    def mark(self, prices: Mapping[str, Decimal]) -> None:
        for symbol, price in prices.items():
            self._instrument(symbol)
            if not isinstance(price, Decimal) or not price.is_finite() or price <= 0:
                raise ValueError("mark price must be a positive finite Decimal")
        self._marks.update(prices)

    def mark_bar_closes(self, prices: Mapping[str, Decimal]) -> None:
        """Mark from bar closes of known symbols; ``Bar`` already guarantees positive finite
        Decimals, so the checks of :meth:`mark` are skipped (the engine's per-bar hot path)."""
        self._marks.update(prices)

    def position(self, symbol: str) -> Position:
        self._instrument(symbol)
        return self._positions.get(symbol) or Position(symbol)

    @property
    def positions(self) -> tuple[Position, ...]:
        """Nonzero positions ordered by symbol."""
        held = self._open
        if held is None:
            held = self._open = tuple(
                p for _, p in sorted(self._positions.items()) if p.quantity != 0
            )
        return held

    def market_value(self, symbol: str) -> Decimal:
        position = self.position(symbol)
        if position.quantity == 0:
            return _ZERO
        return position.quantity * self._marks[symbol] * self._instruments[symbol].multiplier

    @property
    def equity(self) -> Decimal:
        return self.cash + self.net_exposure

    @property
    def net_exposure(self) -> Decimal:
        return sum(self._values(), _ZERO)

    @property
    def gross_exposure(self) -> Decimal:
        return sum((abs(v) for v in self._values()), _ZERO)

    def exposures(self) -> tuple[Decimal, Decimal, Decimal, list[tuple[str, Decimal]]]:
        """``(equity, gross, net, [(symbol, market value)])`` in one pass over the positions."""
        held = self.positions
        values = self._values(held)
        net = sum(values, _ZERO)
        gross = sum((abs(v) for v in values), _ZERO)
        shown = [(p.symbol, v) for p, v in zip(held, values, strict=True)]
        return self.cash + net, gross, net, shown

    def _values(self, held: tuple[Position, ...] | None = None) -> list[Decimal]:
        """Market value of each nonzero position, in symbol order."""
        marks, instruments = self._marks, self._instruments
        return [
            p.quantity * marks[p.symbol] * instruments[p.symbol].multiplier
            for p in (self.positions if held is None else held)
        ]

    @property
    def realized_pnl(self) -> Decimal:
        return sum((p.realized_pnl for p in self._positions.values()), _ZERO)

    @property
    def unrealized_pnl(self) -> Decimal:
        total = _ZERO
        for p in self.positions:
            multiplier = self._instruments[p.symbol].multiplier
            total += p.quantity * (self._marks[p.symbol] - p.avg_price) * multiplier
        return total

    def snapshot(self, ts_ns: int) -> PortfolioSnapshot:
        return PortfolioSnapshot(
            ts_ns=ts_ns,
            cash=self.cash,
            equity=self.equity,
            gross_exposure=self.gross_exposure,
            net_exposure=self.net_exposure,
            realized_pnl=self.realized_pnl,
            unrealized_pnl=self.unrealized_pnl,
            fees_paid=self.fees_paid,
            positions=self.positions,
        )

    def _instrument(self, symbol: str) -> Instrument:
        try:
            return self._instruments[symbol]
        except KeyError:
            raise ValueError(f"unknown symbol {symbol!r}") from None
