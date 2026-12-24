"""Per-run state of the bar engine: order tickets, the benchmark, rules in force, and the
attributes the parts of a run share."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from typing import TYPE_CHECKING, Any, NamedTuple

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
from vietquant.markets.base import MarketRules, TradingCalendar

if TYPE_CHECKING:
    from datetime import date, tzinfo

    from vietquant.backtest.account import BarAccount
    from vietquant.backtest.boards import BoardRuntime, HedgeBook
    from vietquant.backtest.config import BacktestConfig
    from vietquant.backtest.execution import BarExecutionModel
    from vietquant.backtest.futures_lifecycle import RollSpec
    from vietquant.backtest.orders import BarPolicy, ContingencyManager
    from vietquant.backtest.portfolio import Portfolio
    from vietquant.backtest.result import PositionEvent
    from vietquant.backtest.strategy import Strategy
    from vietquant.core.domain import Bar, Fill, Instrument
    from vietquant.data.bars import MarketData
    from vietquant.data.corporate import CorporateAction
    from vietquant.data.universe import Listing

_ZERO = Decimal(0)


class DailyBars(NamedTuple):
    """A symbol with daily (or coarser) bars in a run with intraday bars."""

    stamps: list[int]
    began: list[int]  # when each bar began (UTC ns), in the order of ``stamps``
    held: dict[int, date | None]  # the trade date each stamp holds (None: off the calendar)
    calendar: TradingCalendar | None


class RunState:
    """What one run holds: set by :class:`~vietquant.backtest.simulation.Simulation`, read by the
    classes it is made of (:class:`~vietquant.backtest.order_walk.OrderWalk` and
    :class:`~vietquant.backtest.account_events.AccountEvents`).  Declarations only."""

    time_state: Any
    _acct: BarAccount | None
    _action_warnings: list[str]
    _actions: dict[str, list[CorporateAction]]
    _bars: dict[str, Bar]  # bars closing at the current timestamp
    _basket_links: dict[str, BasketLink]
    _baskets: dict[str, list[int]]
    _benchmark: Benchmark
    _boards: BoardRuntime
    _clocks: dict[str, SymbolClock]
    _config: BacktestConfig
    _contingency: ContingencyManager[int]
    _ctx: Any  # the strategy's Context of the current bar
    _daily: bool
    _daily_bars: dict[str, DailyBars]  # intraday runs: the symbols whose own bars are daily
    _data: MarketData
    _delist_at: dict[int, list[tuple[str, Listing]]]
    _delist_end: list[tuple[str, Listing]]
    _delist_warnings: list[str]
    _exchange: BarExecutionModel
    _fills: list[Fill]
    _futures_warnings: list[str]
    _gtd: set[int]
    _hedge: HedgeBook | None
    _instruments: Mapping[str, Instrument]
    _joined: dict[str, date]  # symbol -> date shares were last converted into it
    _pending: dict[int, Ticket]
    _policy: BarPolicy
    _portfolio: Portfolio
    _position_events: list[PositionEvent]
    _records: dict[str, list[tuple[int, float]]]
    _roll_at: dict[int, list[RollSpec]]
    _stale_references: set[str]  # symbols already warned about a stale ex-date reference
    _strategy: Strategy
    _tickets: dict[int, Ticket]
    _today: date
    _trailing: dict[int, Ticket]
    _ts: int
    _tz_all: tzinfo

    if TYPE_CHECKING:  # methods of one part that another calls

        def _after_fill(self, fill: Fill, before: Decimal, tag: str) -> None: ...

        def _finish(
            self, ticket: Ticket, status: OrderStatus, reason: str, at: int | None = None
        ) -> None: ...

        def _local_date(self, ts_ns: int, tz: tzinfo) -> date: ...

        def _priced(self, instrument: Instrument, clock: SymbolClock | None) -> Instrument: ...

        def _rules_of(self, symbol: str) -> MarketRules | None: ...

        def _tz_of(self, symbol: str | None) -> tzinfo: ...

        submit: Any


@dataclass(slots=True)
class Ticket:
    order: Order
    remaining: Decimal
    notional: Decimal = _ZERO
    status: OrderStatus = OrderStatus.SUBMITTED
    reason: str = ""
    checked: bool = False
    checked_rules: MarketRules | None = None  # the rules the order was last checked against
    prio: int = 0  # queue priority: lower runs first; a modify takes a fresh, later one
    ready_ts: int = 0  # first eligible at a bar strictly after this timestamp
    trail_since: int = 0  # trailing stops fold in bars at or after this timestamp
    day_end: int | None = None  # intraday DAY order: when its trading day ends, once known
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

    A slice stays in cash until its symbol has a first bar; costs are ignored.  When the listing
    of a slice's security ends, the slice is paid out (:meth:`settle`: frozen at the payoff) or
    converted into the successor's shares (:meth:`leave`, then :meth:`join`); closes printed
    later under the old ticker no longer move it.
    """

    def __init__(self, symbols: tuple[str, ...], initial_cash: Decimal) -> None:
        self._slice = initial_cash / len(symbols)
        self._first: dict[str, Decimal] = {}
        self._last: dict[str, Decimal] = {}
        self._terms: dict[str, Decimal] = {}  # slice * last / first, in ``_first`` order
        self._symbols = symbols
        self._members = frozenset(symbols)
        # successor symbol -> slices that follow its closes (keyed by their original symbol)
        self._followers: dict[str, list[str]] = {}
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
        if self._followers:
            for source, keys in self._followers.items():
                close = closes.get(source)
                if close is None:
                    continue
                for key in keys:
                    start = first.get(key)
                    if start is None:
                        start = first[key] = close
                    last[key] = close
                    terms[key] = self._slice * close / start
                self._value = None

    def _slices_of(self, symbol: str) -> list[str]:
        """The slices priced by ``symbol``'s closes: its own (while held) and its followers."""
        keys = list(self._followers.get(symbol, ()))
        if symbol in self._members:
            keys.append(symbol)
        return keys

    def rescale(self, symbol: str, factor: Decimal) -> None:
        """Ex-date price ``factor``: keeps the slice's total return continuous."""
        for key in self._slices_of(symbol):
            if key in self._first:
                self._first[key] *= factor
                self._terms[key] = self._slice * self._last[key] / self._first[key]
                self._value = None

    def settle(self, symbol: str, price: Decimal | None) -> None:
        """The listing of ``symbol``'s security ended paying ``price`` per share (``None``: its
        last close): the slices it prices take that value and stay frozen."""
        keys = self._slices_of(symbol)
        self._followers.pop(symbol, None)
        self._members = self._members - {symbol}
        for key in keys:
            if price is not None and key in self._first:
                self._last[key] = price
                self._terms[key] = self._slice * price / self._first[key]
        self._value = None

    def leave(self, symbol: str, ratio: Decimal) -> list[str]:
        """``symbol``'s shares become ``ratio`` shares of a successor each: the slices it prices
        keep their value, stop moving with its closes and are returned for :meth:`join`."""
        keys = self._slices_of(symbol)
        self._followers.pop(symbol, None)
        self._members = self._members - {symbol}
        for key in keys:
            if key in self._first:
                self._first[key] /= ratio
                self._last[key] /= ratio
        return keys

    def join(self, successor: str, keys: list[str]) -> None:
        """The slices ``keys`` (from :meth:`leave`) move with ``successor``'s closes from now on."""
        if keys:
            self._followers.setdefault(successor, []).extend(keys)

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
