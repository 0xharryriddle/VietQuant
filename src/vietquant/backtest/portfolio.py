"""Multi-asset average-cost ledger with long/short positions, flips and separate fees.

Invariants (``m`` = instrument multiplier, sums over positions):

* ``equity == cash + sum(quantity * mark * m) + receivable + dividends_receivable``
* ``equity == initial_equity + realized_pnl + unrealized_pnl - fees_paid + dividends
  + rights_income + financing + flows``

``dividends`` is the net of cash dividends earned on their ex-dates (negative for short
positions, which pay them; zero unless the engine runs with corporate actions);
``dividends_receivable`` is the part not paid yet (a dividend with a later payment date,
:meth:`accrue_dividend`), which is equity but not cash.  ``initial_equity`` is
``initial_cash`` plus the cost of any seeded position (:meth:`seed_position`).  ``financing`` is
the net of interest, borrow fees, funding and advance fees booked with :meth:`charge` (credits
positive), ``flows`` the net external deposits (:meth:`deposit`) and ``rights_income`` the
proceeds of sold rights.  ``receivable`` is the value of subscription rights not yet paid
(:meth:`add_right`), zero without rights issues.

*Margined* symbols (``margined=``; the engine uses it for futures with a lifecycle config) do
not pay their notional: a fill moves only realized P&L and fees through cash, and such a position
contributes ``quantity * (mark - average) * m`` to equity instead of its notional (the notional
still counts in the exposures).  :meth:`settle_variation` books the daily mark-to-market.

Realized P&L is gross of fees; fees reduce cash and accumulate in ``fees_paid``.
Realized P&L is booked when a fill reduces or flips a position; a flip resets the
average price to the fill price.  All arithmetic is :class:`~decimal.Decimal`
under the default context (28 significant digits), so average prices that are not
exactly representable are rounded at the 28th digit.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from decimal import ROUND_DOWN, Context, Decimal, getcontext

from vietquant.backtest.financing import SettlementLedger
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
        margined: Collection[str] = (),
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
        unknown = sorted(set(margined) - set(instruments))
        if unknown:
            raise ValueError(f"margined symbols without an instrument: {', '.join(unknown)}")
        self.initial_cash = initial_cash
        self.base_currency = base_currency
        self.cash = initial_cash
        self.fees_paid = _ZERO
        self.dividends = _ZERO
        self.dividends_receivable = _ZERO  # earned on the ex-date, paid on the payment date
        self.rights_income = _ZERO
        self.financing = _ZERO
        self.flows = _ZERO
        self.seeded_cost = _ZERO
        self.settlement: SettlementLedger | None = None  # unsettled sale proceeds (opt-in)
        self._margined = frozenset(margined)
        self._rights: list[tuple[str, Decimal, Decimal]] = []  # (symbol, shares, price)
        self._instruments = dict(instruments)
        self._positions: dict[str, Position] = {}
        self._marks: dict[str, Decimal] = {}
        self._open: tuple[Position, ...] | None = None  # cache of ``positions``
        # ``(net_exposure, decimal context it was summed in)``; every method that writes a
        # position or a mark clears it
        self._net: tuple[Decimal, Context] | None = None

    def copy(self) -> Portfolio:
        """Independent ledger for what-if fills; instruments are shared (immutable)."""
        twin = object.__new__(Portfolio)
        state = twin.__dict__
        state.update(self.__dict__)
        state["_positions"] = dict(self._positions)
        state["_marks"] = dict(self._marks)
        state["_rights"] = list(self._rights)
        return twin

    @property
    def initial_equity(self) -> Decimal:
        """Starting cash plus the cost of seeded positions."""
        return self.initial_cash + self.seeded_cost

    def apply(self, fill: Fill) -> None:
        instrument = self._instrument(fill.symbol)
        delta = fill.signed_quantity
        old = self.position(fill.symbol)
        new = _reduce(old, delta, fill.price, instrument.multiplier)
        self._positions[fill.symbol] = new
        self._open = self._net = None
        self._marks[fill.symbol] = fill.price
        if fill.symbol in self._margined:
            self.cash += new.realized_pnl - old.realized_pnl - fill.fee
        else:
            self.cash -= delta * fill.price * instrument.multiplier + fill.fee
        self.fees_paid += fill.fee

    def seed_position(self, symbol: str, quantity: Decimal, avg_price: Decimal) -> None:
        """Start with ``quantity`` held at cost ``avg_price`` (cash is unchanged; the position
        is marked at its cost until the first bar)."""
        instrument = self._instrument(symbol)
        if quantity == 0:
            return
        if not avg_price > 0:
            raise ValueError("initial position cost must be positive")
        self._positions[symbol] = Position(symbol, quantity, avg_price)
        self._marks[symbol] = avg_price
        self._open = self._net = None
        if symbol not in self._margined:
            self.seeded_cost += quantity * avg_price * instrument.multiplier

    def deposit(self, amount: Decimal) -> None:
        """External cash flow (negative: withdrawal); neutral to time-weighted returns."""
        self.cash += amount
        self.flows += amount

    def charge(self, amount: Decimal) -> None:
        """Book a financing cash flow (interest, borrow fee, funding, advance fee); credits are
        positive."""
        self.cash += amount
        self.financing += amount

    def settle_variation(self, symbol: str, price: Decimal) -> Decimal:
        """Daily mark-to-market of a margined position at ``price``: the variation is credited
        to cash and realized P&L and the average price resets to ``price``."""
        instrument = self._instrument(symbol)
        position = self.position(symbol)
        if position.quantity == 0:
            return _ZERO
        variation = position.quantity * (price - position.avg_price) * instrument.multiplier
        self._positions[symbol] = Position(
            symbol, position.quantity, price, position.realized_pnl + variation
        )
        self._open = self._net = None
        self.cash += variation
        return variation

    def add_right(self, symbol: str, shares: Decimal, price: Decimal) -> None:
        """Register ``shares`` of unpaid subscription rights at ``price`` (valued at
        ``shares * max(mark - price, 0)`` in equity until paid or dropped)."""
        self._instrument(symbol)
        self._rights.append((symbol, shares, price))

    def drop_right(self, symbol: str, shares: Decimal, price: Decimal) -> None:
        self._rights.remove((symbol, shares, price))

    @property
    def receivable(self) -> Decimal:
        total = _ZERO
        for symbol, shares, price in self._rights:
            mark = self._marks.get(symbol)
            if mark is not None and mark > price:
                total += shares * (mark - price) * self._instruments[symbol].multiplier
        return total

    def credit_rights_sale(self, amount: Decimal) -> None:
        self.cash += amount
        self.rights_income += amount

    def _basis(self) -> Decimal:
        """Cost basis of margined positions (their notional is not part of equity)."""
        total = _ZERO
        for symbol in self._margined:
            p = self._positions.get(symbol)
            if p is not None and p.quantity != 0:
                total += p.quantity * p.avg_price * self._instruments[symbol].multiplier
        return total

    def credit_dividend(self, amount: Decimal) -> None:
        """Book net dividend cash (negative for a short position paying the dividend)."""
        self.cash += amount
        self.dividends += amount

    def accrue_dividend(self, amount: Decimal) -> None:
        """Book a dividend earned on its ex-date and paid later: income and a receivable now,
        cash on the payment date (:meth:`collect_dividend`); negative for a short paying it."""
        self.dividends += amount
        self.dividends_receivable += amount

    def collect_dividend(self, amount: Decimal) -> None:
        """Payment date: ``amount`` of the dividend receivable becomes cash."""
        self.dividends_receivable -= amount
        self.cash += amount

    def rescale_mark(self, symbol: str, factor: Decimal) -> None:
        """Multiply the last mark by an ex-date price ``factor`` (no-op without a mark)."""
        self._instrument(symbol)
        if symbol in self._marks:
            self._marks[symbol] *= factor
            self._net = None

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
        self._open = self._net = None
        self.cash += cash
        return cash

    def detach(self, symbol: str) -> Position:
        """Ticker change or share exchange: take the holding of ``symbol`` (with its cost basis
        and realized P&L) out for :meth:`attach`; cash does not change."""
        position = self.position(symbol)
        self._positions[symbol] = Position(symbol)
        self._open = self._net = None
        return position

    def attach(self, position: Position, successor: str, ratio: Decimal, price: Decimal) -> Decimal:
        """Ticker change or share exchange: the holding ``position`` (from :meth:`detach`)
        becomes ``ratio`` shares of ``successor`` per share, with no trade.

        Whole shares are kept (truncated toward zero) at the same total cost basis and the
        fractional remainder is settled in cash at ``price`` per successor share, as in
        :meth:`scale_position`; the realized P&L moves with the position.  A holding of
        ``successor`` already there is added to (or netted against, realizing at the moved cost).
        Without a mark, ``successor`` is marked at ``price``.  Cash changes only by the fraction.
        Returns the cash credited."""
        symbol = position.symbol
        instrument = self._instrument(symbol)
        target = self._instrument(successor)
        if target.multiplier != instrument.multiplier or (symbol in self._margined) != (
            successor in self._margined
        ):
            raise ValueError(
                f"{symbol} cannot become {successor}: their multipliers or ledgers differ"
            )
        raw = position.quantity * ratio
        whole = raw.to_integral_value(rounding=ROUND_DOWN)
        fraction = raw - whole
        avg = position.avg_price / ratio
        realized = position.realized_pnl
        cash = _ZERO
        if fraction:
            cash = fraction * price * instrument.multiplier
            realized += fraction * (price - avg) * instrument.multiplier
        held = self.position(successor)
        if held.quantity == 0:
            moved = Position(successor, whole, avg if whole else _ZERO, held.realized_pnl)
        elif whole:
            moved = _reduce(held, whole, avg, instrument.multiplier)
        else:
            moved = held
        self._positions[successor] = Position(
            successor, moved.quantity, moved.avg_price, moved.realized_pnl + realized
        )
        self._marks.setdefault(successor, price)
        self._open = self._net = None
        if fraction:
            self.cash += cash
        return cash

    def reinvest(self, symbol: str, quantity: Decimal, price: Decimal) -> None:
        """Buy from cash without fee or order (dividend reinvestment)."""
        instrument = self._instrument(symbol)
        self._positions[symbol] = _reduce(
            self.position(symbol), quantity, price, instrument.multiplier
        )
        self._open = self._net = None
        self.cash -= quantity * price * instrument.multiplier

    def mark(self, prices: Mapping[str, Decimal]) -> None:
        for symbol, price in prices.items():
            self._instrument(symbol)
            if not isinstance(price, Decimal) or not price.is_finite() or price <= 0:
                raise ValueError("mark price must be a positive finite Decimal")
        self._marks.update(prices)
        self._net = None

    def mark_bar_closes(self, prices: Mapping[str, Decimal]) -> None:
        """Mark from bar closes of known symbols; ``Bar`` already guarantees positive finite
        Decimals, so the checks of :meth:`mark` are skipped (the engine's per-bar hot path)."""
        self._marks.update(prices)
        self._net = None

    def mark_of(self, symbol: str) -> Decimal | None:
        """Latest mark of ``symbol`` (``None`` before its first price)."""
        return self._marks.get(symbol)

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
        return self._equity(self.net_exposure)

    def _equity(self, net: Decimal) -> Decimal:
        total = self.cash + net
        if self.dividends_receivable:
            total += self.dividends_receivable
        if self._margined:
            total -= self._basis()
        if self._rights:
            total += self.receivable
        return total

    @property
    def net_exposure(self) -> Decimal:
        cached, context = self._net, getcontext()
        if cached is not None and cached[1] is context:
            return cached[0]
        net = sum(self._values(), _ZERO)
        self._net = (net, context)
        return net

    @property
    def gross_exposure(self) -> Decimal:
        return sum((abs(v) for v in self._values()), _ZERO)

    def exposures(self) -> tuple[Decimal, Decimal, Decimal, list[tuple[str, Decimal]]]:
        """``(equity, gross, net, [(symbol, market value)])`` in one pass over the positions."""
        held = self._open
        if held is None:
            held = self.positions
        if not held:
            return self._equity(_ZERO), _ZERO, _ZERO, []
        marks, instruments = self._marks, self._instruments
        values = [p.quantity * marks[p.symbol] * instruments[p.symbol].multiplier for p in held]
        net = sum(values, _ZERO)
        self._net = (net, getcontext())
        gross = sum(map(abs, values), _ZERO)
        shown = [(p.symbol, v) for p, v in zip(held, values, strict=True)]
        return self._equity(net), gross, net, shown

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
