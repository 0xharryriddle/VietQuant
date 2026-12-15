"""Per-run state objects of the bar engine: order tickets, the benchmark, rules in force."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from vietquant.backtest.orders import (
    BarOrder,
    BasketLink,
)
from vietquant.backtest.result import OrderRecord
from vietquant.backtest.venue import SymbolClock
from vietquant.core.domain import (
    Order,
    OrderStatus,
    OrderUpdate,
)
from vietquant.markets.base import MarketRules

_ZERO = Decimal(0)


@dataclass(slots=True)
class Ticket:
    order: Order
    remaining: Decimal
    notional: Decimal = _ZERO
    status: OrderStatus = OrderStatus.SUBMITTED
    reason: str = ""
    checked: bool = False
    prio: int = 0  # queue priority: lower runs first; a modify takes a fresh, later one
    ready_ts: int = 0  # first eligible at a bar strictly after this timestamp
    trail_since: int = 0  # trailing stops fold in bars at or after this timestamp
    bo: BarOrder | None = None  # conditional / extended state (None for a plain order)
    held: bool = False  # contingent child waiting for its parent
    room: bool = False  # FOL room already taken (or checked) for this buy order
    nominal: Decimal = _ZERO  # requested quantity before any OUO reduction
    reduced: Decimal = _ZERO
    basket: BasketLink | None = None  # leg of a combo order
    history: list[tuple[int, OrderStatus, str, Decimal]] = field(default_factory=list)

    def record(self) -> OrderRecord:
        filled = self.order.quantity - self.remaining
        avg = self.notional / filled if filled else None
        history = tuple(OrderUpdate(self.order.id, s, ts, f, why) for ts, s, why, f in self.history)
        bo = self.bo
        return OrderRecord(
            self.order,
            self.status,
            filled,
            avg,
            self.reason,
            history,
            bo is not None and bo.emulated,
            None if bo is None else bo.cond.level,
        )


class Benchmark:
    """Buy-and-hold of equal capital slices, each entered at its symbol's first close.

    A slice stays in cash until its symbol has a first bar; costs are ignored.
    """

    def __init__(self, symbols: tuple[str, ...], initial_cash: Decimal) -> None:
        self._slice = initial_cash / len(symbols)
        self._first: dict[str, Decimal] = {}
        self._last: dict[str, Decimal] = {}
        self._terms: dict[str, Decimal] = {}  # slice * last / first, in ``_first`` order
        self._symbols = symbols
        self._members = frozenset(symbols)
        self._value: Decimal | None = None  # ``equity`` until a close or a rescale changes it
        self._pad_n = -1
        self._pad = _ZERO

    def update(self, closes: Mapping[str, Decimal]) -> None:
        members, first, last, terms = self._members, self._first, self._last, self._terms
        for symbol, close in closes.items():
            if symbol not in members:
                continue
            start = first.get(symbol)
            if start is None:
                start = first[symbol] = close
            last[symbol] = close
            terms[symbol] = self._slice * close / start
            self._value = None

    def rescale(self, symbol: str, factor: Decimal) -> None:
        """Ex-date price ``factor``: keeps the slice's total return continuous."""
        if symbol in self._first:
            self._first[symbol] *= factor
            self._terms[symbol] = self._slice * self._last[symbol] / self._first[symbol]
            self._value = None

    @property
    def equity(self) -> Decimal:
        value = self._value
        if value is None:
            entered = len(self._first)
            if entered != self._pad_n:  # the slices still in cash change only on a first bar
                self._pad_n = entered
                self._pad = self._slice * (len(self._symbols) - entered)
            value = self._value = self._pad + sum(self._terms.values(), _ZERO)
        return value


class InForce(Mapping):
    """``symbol -> rules in force now`` over the symbol clocks (the fee model reads this)."""

    def __init__(self, clocks: Mapping[str, SymbolClock], symbols: Mapping[str, Any]) -> None:
        self._clocks = clocks
        self._symbols = symbols

    def __getitem__(self, symbol: str) -> MarketRules:
        if symbol in self._symbols:
            rules = self._clocks[symbol].rules
            if rules is not None:
                return rules
        raise KeyError(symbol)

    def __iter__(self):  # type: ignore[no-untyped-def]
        return iter(self._symbols)

    def __len__(self) -> int:
        return len(self._symbols)
