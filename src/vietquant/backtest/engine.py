"""Event-driven bar backtest engine.

Timing contract: an order created while handling bar ``t`` (``on_start``, ``on_bar``
or ``on_fill``) is first eligible at the next bar of its symbol, so a strategy never
trades on information it could not have had.  Per timestamp the engine (1) executes
eligible pending orders, position-reducing ones first so proceeds fund the rest, (2) marks the
portfolio at the closes, (3) records the state and (4) calls ``Strategy.on_bar``.

Risk rules, checked per fill against a trial copy of the ledger:

* ``max_leverage`` bounds ``requirement / equity``, where ``requirement`` is
  ``sum(|market value|)`` over positions without a margin rate plus
  ``sum(margin * |market value|)`` over positions whose rules carry ``margin`` (futures); with no
  margined symbol it is the gross exposure.  Equity is cash plus marked positions, unchanged by
  margin.  A fill that increases the absolute position is rejected (the whole order, status
  ``REJECTED``) if it would leave the requirement above ``max_leverage * equity``.  With the
  default ``1.0`` a long-only cash book cannot borrow, shorts are limited to the equity they are
  collateralized by, and a 17% margin futures book may hold about 5.9x notional.  Fills that
  reduce a position are never rejected.  Ruin and halt behaviour is unchanged.
* ``allow_short=False`` rejects any fill that would leave a negative position.

Orders for a symbol with no bar at a timestamp wait (GTC) or expire (DAY/IOC/FOK).
GTC orders still open after the last bar are reported with reason ``unfilled at end of data``.
If marked equity reaches zero or below the account is ruined: open orders are cancelled and
the run stops at that bar (there is no margin call or liquidation model).

Market rules (opt-in, ``BacktestConfig.markets``): a symbol mapped to a
:class:`~vietquant.markets.base.MarketRules` or an effective-dated
:class:`~vietquant.markets.rulebook.Rulebook` follows its venue.  A rulebook is resolved by the bar
date whenever the date rolls: band, ticks, lots, settlement, sessions and fees all follow the
version in force that day, and a T+n release date uses the rules of the trade date (a bar dated
before a rulebook's first version is an error).  Symbols without rules, and runs without
``markets``, behave exactly as before.  For a ruled symbol:

* Order entry conforms to the venue.  ``rounding="round"`` (default) rounds quantity down to a
  board-lot multiple (an order below one lot is rejected unless the venue allows odd lots) and
  snaps limit prices to the tick ladder passively (buys down, sells up); ``rounding="reject"``
  leaves both to the checks below.  The order record shows the conformed quantity and price.
  ``Instrument.lot_size`` and ``tick_size`` still drive ``Context`` sizing; set them from the
  rules (the lab does) so the two agree.
* The first time an order meets a bar in which it could trade it is checked once with
  ``MarketRules.check_order`` (lot, order cap, tick grid, daily price band around the previous
  close, rescaled on ex-dates); a violation rejects the order with the venue's reason.
* Fill windows follow the calendar (see :mod:`vietquant.backtest.venue`): non-trading days and,
  for intraday bars, non-continuous phases do not trade; ``AT_OPEN``/``AT_CLOSE`` fill at the open
  of the day's first / close of its last eligible bar.  A bar locked at the ceiling (all four
  prices equal) fills no buys, one locked at the floor no sells: those orders wait, or lapse if
  DAY/IOC/FOK.  The rules' ``wide_band`` replaces the band on a symbol's first listing day (needs
  ``universe``) and on its first bar after ``wide_band_after_days`` missed trading days.
* Without an explicit ``cost`` model, fees come from ``rules.fees`` (including the sell tax).
* ``allow_short`` is the conjunction of the config and the rules.  With T+n settlement and
  ``sell_unsettled=False``, shares bought on date D are sellable from
  ``calendar.add_trading_days(D, n)``; a sell of more settled shares is rejected.  Sale proceeds
  are usable immediately (cash settlement is not delayed); only the shares are locked.

Corporate actions (opt-in, ``BacktestConfig.corporate_actions``) apply at the first bar dated on or
after the ex-date, before that bar's orders: cash dividends are credited to holders of the
previous close (net of ``dividend_tax``; shorts pay gross), bonus/split shares are added with the
cost basis preserved and fractional shares paid in cash at the ex-date reference price, marks and
benchmark are rescaled, and resting limit orders are cancelled on share-changing actions.  Bonus
shares are credited on the ex-date; with ``CorporateAction.listing_date`` the new shares cannot be
sold before that date (real VN bonus shares list weeks after the ex-date).  Rights issues are not
simulated and are rejected.

Universe (opt-in, ``BacktestConfig.universe``): an order for a symbol that is not listed on its
bar date is rejected with ``"<symbol> not listed on <date>"``.  When a held symbol's final listing
spell ends (the first timeline bar dated on or after ``end``, else the end of the data) the
position is closed by a synthetic fill at the spell's ``delist_value`` (the last close if
``None``; ``0`` is a total loss) with zero fee and tag ``"delisting"``, recorded as a fill and as
an order with reason ``delisted``, and reported in ``warnings``.  ``Context.is_listed``,
``listed`` and ``members`` answer as of the context's date.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, tzinfo
from decimal import ROUND_FLOOR, Decimal
from typing import Any

from vietquant.backtest.execution import (
    BarExecutionModel,
    CostModel,
    MarketFees,
    NoSlippage,
    SlippageModel,
    SyntheticFill,
    ZeroCost,
)
from vietquant.backtest.portfolio import Portfolio, Position
from vietquant.backtest.strategy import Context, Strategy
from vietquant.backtest.venue import DAILY_GAP_NS, SymbolClock
from vietquant.core.domain import (
    Bar,
    Fill,
    Instrument,
    Order,
    OrderStatus,
    OrderType,
    Side,
    TimeInForce,
    from_ns,
)
from vietquant.data.bars import MarketData
from vietquant.data.corporate import (
    ActionType,
    CorporateAction,
    check_symbols,
    price_factor,
)
from vietquant.data.universe import Universe
from vietquant.markets.base import MarketRules
from vietquant.markets.rulebook import Rulebook, all_rules, latest_rules

_ZERO = Decimal(0)


@dataclass(frozen=True, slots=True)
class BacktestConfig:
    initial_cash: Decimal = Decimal(100_000)
    base_currency: str = "USD"
    cost: CostModel | None = None
    slippage: SlippageModel = field(default_factory=NoSlippage)
    max_participation: Decimal | None = None
    benchmark: str | None = None
    max_leverage: Decimal = Decimal(1)
    allow_short: bool = True
    markets: Mapping[str, MarketRules | Rulebook] = field(default_factory=dict)
    rounding: str = "round"
    corporate_actions: tuple[CorporateAction, ...] = ()
    dividend_tax: Decimal = _ZERO
    reinvest_dividends: bool = False
    universe: Universe | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.initial_cash, Decimal) or not self.initial_cash > 0:
            raise ValueError("initial_cash must be a positive Decimal")
        if not isinstance(self.max_leverage, Decimal) or not self.max_leverage > 0:
            raise ValueError("max_leverage must be a positive Decimal")
        for symbol, rules in self.markets.items():
            if not isinstance(symbol, str) or not isinstance(rules, MarketRules | Rulebook):
                raise ValueError("markets must map symbol strings to MarketRules or Rulebook")
        if self.universe is not None and not isinstance(self.universe, Universe):
            raise ValueError("universe must be a Universe")
        if self.rounding not in ("round", "reject"):
            raise ValueError("rounding must be 'round' or 'reject'")
        if not isinstance(self.dividend_tax, Decimal) or not _ZERO <= self.dividend_tax < 1:
            raise ValueError("dividend_tax must be a Decimal in [0, 1)")
        for action in self.corporate_actions:
            if not isinstance(action, CorporateAction):
                raise ValueError("corporate_actions must be CorporateAction records")
            if action.type is ActionType.RIGHTS:
                raise ValueError(
                    f"{action.symbol} {action.ex_date}: rights issues are not simulated by the "
                    "engine (use adjust_bars for a price adjustment)"
                )


@dataclass(frozen=True, slots=True)
class OrderRecord:
    order: Order
    status: OrderStatus
    filled_quantity: Decimal
    avg_price: Decimal | None
    reason: str


@dataclass(frozen=True, slots=True, eq=False)
class BacktestResult:
    timestamps: tuple[int, ...]
    equity: tuple[Decimal, ...]
    cash: tuple[Decimal, ...]
    benchmark_equity: tuple[Decimal, ...] | None
    gross_exposure: tuple[Decimal, ...]
    net_exposure: tuple[Decimal, ...]
    weights: tuple[dict[str, float], ...]
    fills: tuple[Fill, ...]
    orders: tuple[OrderRecord, ...]
    records: dict[str, tuple[tuple[int, float], ...]]
    strategy_name: str
    strategy_params: dict[str, object]
    warnings: tuple[str, ...]
    final_positions: tuple[Position, ...]

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form: Decimals as strings, enums as values."""
        return {
            "timestamps": list(self.timestamps),
            "equity": _strs(self.equity),
            "cash": _strs(self.cash),
            "benchmark_equity": None
            if self.benchmark_equity is None
            else _strs(self.benchmark_equity),
            "gross_exposure": _strs(self.gross_exposure),
            "net_exposure": _strs(self.net_exposure),
            "weights": [dict(w) for w in self.weights],
            "fills": [_fill_dict(f) for f in self.fills],
            "orders": [_record_dict(r) for r in self.orders],
            "records": {k: [list(p) for p in v] for k, v in self.records.items()},
            "strategy_name": self.strategy_name,
            "strategy_params": _json_safe(self.strategy_params),
            "warnings": list(self.warnings),
            "final_positions": [
                {
                    "symbol": p.symbol,
                    "quantity": str(p.quantity),
                    "avg_price": str(p.avg_price),
                    "realized_pnl": str(p.realized_pnl),
                }
                for p in self.final_positions
            ],
        }


def _strs(values: tuple[Decimal, ...]) -> list[str]:
    return [str(v) for v in values]


def _fill_dict(f: Fill) -> dict[str, Any]:
    return {
        "order_id": f.order_id,
        "symbol": f.symbol,
        "side": f.side.value,
        "quantity": str(f.quantity),
        "price": str(f.price),
        "ts_ns": f.ts_ns,
        "fee": str(f.fee),
        "liquidity": f.liquidity.value,
    }


def _record_dict(r: OrderRecord) -> dict[str, Any]:
    o = r.order
    return {
        "id": o.id,
        "symbol": o.symbol,
        "side": o.side.value,
        "quantity": str(o.quantity),
        "type": o.type.value,
        "limit_price": None if o.limit_price is None else str(o.limit_price),
        "tif": o.tif.value,
        "ts_ns": o.ts_ns,
        "tag": o.tag,
        "status": r.status.value,
        "filled_quantity": str(r.filled_quantity),
        "avg_price": None if r.avg_price is None else str(r.avg_price),
        "reason": r.reason,
    }


def _json_safe(value: object) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple | set | frozenset):
        return [_json_safe(v) for v in value]
    if isinstance(value, Decimal):
        return str(value)
    return value


@dataclass(slots=True)
class _Ticket:
    order: Order
    remaining: Decimal
    notional: Decimal = _ZERO
    status: OrderStatus = OrderStatus.SUBMITTED
    reason: str = ""
    checked: bool = False

    def record(self) -> OrderRecord:
        filled = self.order.quantity - self.remaining
        avg = self.notional / filled if filled else None
        return OrderRecord(self.order, self.status, filled, avg, self.reason)


class _Benchmark:
    """Buy-and-hold of equal capital slices, each entered at its symbol's first close.

    A slice stays in cash until its symbol has a first bar; costs are ignored.
    """

    def __init__(self, symbols: tuple[str, ...], initial_cash: Decimal) -> None:
        self._slice = initial_cash / len(symbols)
        self._first: dict[str, Decimal] = {}
        self._last: dict[str, Decimal] = {}
        self._symbols = symbols
        self._members = frozenset(symbols)

    def update(self, closes: Mapping[str, Decimal]) -> None:
        for symbol, close in closes.items():
            if symbol not in self._members:
                continue
            self._first.setdefault(symbol, close)
            self._last[symbol] = close

    def rescale(self, symbol: str, factor: Decimal) -> None:
        """Ex-date price ``factor``: keeps the slice's total return continuous."""
        if symbol in self._first:
            self._first[symbol] *= factor

    @property
    def equity(self) -> Decimal:
        total = self._slice * (len(self._symbols) - len(self._first))
        return total + sum(
            (self._slice * self._last[s] / self._first[s] for s in self._first), _ZERO
        )


class _InForce(Mapping):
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


class _Simulation:
    """One backtest run; also the order channel handed to the strategy context."""

    def __init__(
        self,
        data: MarketData,
        instruments: Mapping[str, Instrument],
        strategy: Strategy,
        config: BacktestConfig,
    ) -> None:
        self._data = data
        self._instruments = instruments
        self._strategy = strategy
        self._config = config
        timeline = data.timeline
        gaps = [b - a for a, b in zip(timeline, timeline[1:], strict=False)]
        self._daily = not gaps or min(gaps) >= DAILY_GAP_NS
        self._clocks = self._build_clocks()
        cost = config.cost
        if cost is None:
            cost = (
                MarketFees(_InForce(self._clocks, config.markets), ZeroCost())
                if config.markets
                else ZeroCost()
            )
        self._exchange = BarExecutionModel(cost, config.slippage, config.max_participation)
        self._portfolio = Portfolio(config.initial_cash, instruments, config.base_currency)
        bench = (config.benchmark,) if config.benchmark else data.symbols
        self._benchmark = _Benchmark(bench, config.initial_cash)
        self._ctx: Context | None = None
        self._series = {s: data.rows(s) for s in data.symbols}
        self._cursor = dict.fromkeys(self._series, 0)
        self._bars: dict[str, Bar] = {}  # bars closing at the current timestamp
        self._ts = 0
        self._next_id = 1
        self._tickets: dict[int, _Ticket] = {}
        self._pending: dict[int, _Ticket] = {}
        self._fills: list[Fill] = []
        self._records: dict[str, list[tuple[int, float]]] = {}
        self._ruined_at: int | None = None
        self._delist_at: dict[int, list[str]] = {}
        self._delist_end: list[str] = []
        self._delist_warnings: list[str] = []
        self._plan_delistings()
        self._actions: dict[str, list[CorporateAction]] = {}
        for action in sorted(config.corporate_actions, key=lambda a: a.ex_date):
            self._actions.setdefault(action.symbol, []).append(action)

    def _build_clocks(self) -> dict[str, SymbolClock]:
        config = self._config
        symbols = set(config.markets) | {a.symbol for a in config.corporate_actions}
        universe = config.universe
        if universe is not None:
            symbols |= set(self._data.symbols)
        clocks: dict[str, SymbolClock] = {}
        for symbol in sorted(symbols):
            source = config.markets.get(symbol)
            new_listing = None
            if universe is not None:
                new_listing = lambda day, s=symbol: universe.is_new_listing(s, day)  # noqa: E731
            clocks[symbol] = SymbolClock(
                None if source is None else latest_rules(source),
                self._daily,
                book=source if isinstance(source, Rulebook) else None,
                new_listing=new_listing,
            )
        return clocks

    def _tz_of(self, symbol: str | None) -> tzinfo:
        """Venue timezone of ``symbol``'s rules; for no symbol the single common one, else UTC."""
        if symbol is not None:
            clock = self._clocks.get(symbol)
            return UTC if clock is None else clock.tz
        zones = {c.tz for c in self._clocks.values() if c.rules is not None}
        return zones.pop() if len(zones) == 1 else UTC

    def _local_date(self, ts_ns: int, tz: tzinfo) -> date:
        instant = ts_ns if self._daily else ts_ns - 1
        return from_ns(instant).astimezone(tz).date()

    def universe_at(self, ts_ns: int, symbol: str | None) -> tuple[Universe, date] | None:
        """``(universe, date)`` a context at ``ts_ns`` sees, or ``None`` without a universe."""
        universe = self._config.universe
        if universe is None:
            return None
        return universe, self._local_date(ts_ns, self._tz_of(symbol))

    def _plan_delistings(self) -> None:
        """First timeline bar dated on or after each final spell's end, else the end of data."""
        universe = self._config.universe
        if universe is None:
            return
        timeline = self._data.timeline
        for symbol in self._data.symbols:
            spell = universe.delisting(symbol)
            if spell is None:
                continue
            assert spell.end is not None
            tz = self._tz_of(symbol)
            for ts in timeline:
                if self._local_date(ts, tz) >= spell.end:
                    self._delist_at.setdefault(ts, []).append(symbol)
                    break
            else:
                self._delist_end.append(symbol)

    # -- OrderSink -----------------------------------------------------------------

    def submit(
        self,
        symbol: str,
        side: Side,
        quantity: Decimal,
        limit_price: Decimal | None,
        tif: TimeInForce,
        tag: str,
        order_type: OrderType = OrderType.MARKET,
    ) -> int:
        if limit_price is not None:
            order_type = OrderType.LIMIT
        reason = ""
        clock = self._clocks.get(symbol)
        if clock is not None and clock.rules is not None:
            quantity, limit_price, reason = self._conform(clock.rules, side, quantity, limit_price)
        order = Order(
            self._next_id, symbol, side, quantity, order_type, limit_price, tif, self._ts, tag
        )
        ticket = _Ticket(order, quantity)
        self._tickets[order.id] = ticket
        if reason:
            ticket.status, ticket.reason = OrderStatus.REJECTED, reason
        else:
            self._pending[order.id] = ticket
        self._next_id += 1
        return order.id

    def _conform(
        self, rules: MarketRules, side: Side, quantity: Decimal, limit: Decimal | None
    ) -> tuple[Decimal, Decimal | None, str]:
        """Round quantity down to lots and snap the limit to the ladder (``rounding="round"``)."""
        if self._config.rounding == "reject":
            return quantity, limit, ""
        lot = rules.lot_size
        if quantity >= lot:  # board lots: round down; odd lots (below one lot) pass if allowed
            quantity = (quantity / lot).to_integral_value(rounding=ROUND_FLOOR) * lot
        elif not rules.odd_lot_allowed:
            return quantity, limit, f"quantity {quantity} is below one lot ({lot})"
        if limit is not None:
            snapped = rules.ticks.round(limit, side)
            if snapped <= 0:
                return quantity, limit, f"limit price {limit} rounds to zero on the tick ladder"
            limit = snapped
        return quantity, limit, ""

    def cancel(self, order_id: int) -> bool:
        ticket = self._pending.get(order_id)
        if ticket is None:
            return False
        self._finish(ticket, OrderStatus.CANCELLED, "cancelled by strategy")
        return True

    def open_orders(self, symbol: str | None) -> tuple[Order, ...]:
        return tuple(
            t.order for t in self._pending.values() if symbol is None or t.order.symbol == symbol
        )

    def record(self, ts_ns: int, values: Mapping[str, float]) -> None:
        for name, value in values.items():
            self._records.setdefault(name, []).append((ts_ns, value))

    # -- run -----------------------------------------------------------------------

    def run(self) -> BacktestResult:
        timeline = self._data.timeline
        self._enter(timeline[0])
        self._strategy.on_start(self._ctx)
        rows: list[tuple[Decimal, ...]] = []
        weights: list[dict[str, float]] = []
        bench: list[Decimal] = []
        portfolio = self._portfolio
        for ts in timeline:
            self._enter(ts)
            self._load_bars(ts)
            self._begin_bar()
            for symbol in self._delist_at.get(ts, ()):
                self._liquidate(symbol)
            if self._pending:
                self._execute_pending()
            self._mark()
            equity, gross, net, values = portfolio.exposures()
            rows.append((equity, portfolio.cash, gross, net))
            weights.append(self._weights(equity, values))
            bench.append(self._benchmark.equity)
            if equity <= 0:
                self._halt(ts)
                break
            self._strategy.on_bar(self._ctx)
        if self._ruined_at is None and self._delist_end:
            closed = [self._liquidate(symbol, at_end=True) for symbol in self._delist_end]
            if any(closed):  # the last recorded state predates the liquidation
                equity, gross, net, values = portfolio.exposures()
                rows[-1] = (equity, portfolio.cash, gross, net)
                weights[-1] = self._weights(equity, values)
        self._strategy.on_end(self._ctx)
        equity, cash, gross, net = (tuple(col) for col in zip(*rows, strict=True))
        warnings = self._warnings()
        return BacktestResult(
            timestamps=timeline[: len(rows)],
            equity=equity,
            cash=cash,
            benchmark_equity=tuple(bench),
            gross_exposure=gross,
            net_exposure=net,
            weights=tuple(weights),
            fills=tuple(self._fills),
            orders=tuple(t.record() for t in self._tickets.values()),
            records={k: tuple(v) for k, v in self._records.items()},
            strategy_name=self._strategy.name,
            strategy_params=self._strategy.params,
            warnings=warnings,
            final_positions=self._portfolio.positions,
        )

    def _enter(self, ts: int) -> None:
        self._ts = ts
        self._ctx = Context(ts, self._data, self._instruments, self._portfolio, self)

    def _load_bars(self, ts: int) -> None:
        """Bars closing exactly at ``ts``: each symbol's cursor only ever moves forward."""
        bars: dict[str, Bar] = {}
        cursor = self._cursor
        for symbol, series in self._series.items():
            i = cursor[symbol]
            if i < len(series) and series[i].ts_ns == ts:
                bars[symbol] = series[i]
                cursor[symbol] = i + 1
        self._bars = bars

    def _mark(self) -> None:
        closes = {s: b.close for s, b in self._bars.items()}
        self._portfolio.mark_bar_closes(closes)
        self._benchmark.update(closes)

    @staticmethod
    def _weights(equity: Decimal, values: list[tuple[str, Decimal]]) -> dict[str, float]:
        if equity <= 0:
            return {}
        return {symbol: float(value / equity) for symbol, value in values}

    # -- venue state and corporate actions -------------------------------------------

    def _begin_bar(self) -> None:
        for symbol, clock in self._clocks.items():
            bar = self._bars.get(symbol)
            if bar is None:
                continue
            clock.advance(bar)
            if clock.rolled:
                self._ex_dates(symbol, clock)
            clock.finish(bar)

    def _ex_dates(self, symbol: str, clock: SymbolClock) -> None:
        """Apply every action whose ex-date has arrived (needs an earlier bar for a reference)."""
        todo = self._actions.get(symbol, [])
        while todo and clock.date is not None and todo[0].ex_date <= clock.date:
            action = todo.pop(0)
            if clock.reference is not None:
                self._apply_action(action, clock, clock.reference)

    def _apply_action(self, action: CorporateAction, clock: SymbolClock, previous: Decimal) -> None:
        symbol = action.symbol
        factor = price_factor(action, previous)
        clock.reference = reference = previous * factor
        portfolio = self._portfolio
        portfolio.rescale_mark(symbol, factor)
        self._benchmark.rescale(symbol, factor)
        quantity = portfolio.position(symbol).quantity
        if action.type is ActionType.CASH_DIVIDEND:
            if quantity > 0:
                net = quantity * action.value * (1 - self._config.dividend_tax)
                portfolio.credit_dividend(net)
                if self._config.reinvest_dividends:
                    portfolio.reinvest(symbol, net / reference, reference)
            elif quantity < 0:
                portfolio.credit_dividend(quantity * action.value)
            return
        if quantity != 0:
            portfolio.scale_position(symbol, action.share_ratio, reference)
            if action.listing_date is not None:
                added = portfolio.position(symbol).quantity - quantity
                clock.lock_until_listed(action.listing_date, added)
        for ticket in list(self._pending.values()):
            if ticket.order.symbol == symbol and ticket.order.type is OrderType.LIMIT:
                self._finish(
                    ticket,
                    OrderStatus.CANCELLED,
                    f"limit order cancelled at {action.type.value} ex-date",
                )

    # -- execution -----------------------------------------------------------------

    def _execute_pending(self) -> None:
        eligible = [t for t in self._pending.values() if t.order.ts_ns < self._ts]
        eligible.sort(key=lambda t: (self._adds_risk(t), t.order.id))
        volume_used: dict[str, Decimal] = {}
        for ticket in eligible:
            if ticket.order.id not in self._pending:
                continue  # cancelled by an on_fill callback earlier in this bar
            bar = self._bars.get(ticket.order.symbol)
            if bar is not None:
                self._attempt(ticket, bar, volume_used)
            if ticket.order.id in self._pending and ticket.order.tif is not TimeInForce.GTC:
                self._finish(ticket, *self._lapse(ticket))

    def _adds_risk(self, ticket: _Ticket) -> bool:
        """True if filling the order in full would enlarge the symbol's absolute position."""
        held = self._portfolio.position(ticket.order.symbol).quantity
        sign = ticket.order.side.sign
        return abs(held + sign * ticket.remaining) > abs(held)

    def _attempt(self, ticket: _Ticket, bar: Bar, volume_used: dict[str, Decimal]) -> None:
        order = ticket.order
        clock = self._clocks.get(order.symbol)
        universe = self._config.universe
        if (
            universe is not None
            and clock is not None
            and clock.date is not None
            and not universe.is_listed(order.symbol, clock.date)
        ):
            self._finish(ticket, OrderStatus.REJECTED, f"{order.symbol} not listed on {clock.date}")
            return
        if clock is not None and clock.rules is not None and not self._venue_allows(ticket, clock):
            return
        instrument = self._instruments[order.symbol]
        used = volume_used.get(order.symbol, _ZERO)
        fill = self._exchange.execute(order, ticket.remaining, bar, instrument, used)
        if fill is None:
            return
        reason = self._violation(fill)
        if reason:
            self._finish(ticket, OrderStatus.REJECTED, reason)
            return
        before = self._portfolio.position(order.symbol).quantity
        self._portfolio.apply(fill)
        if clock is not None and fill.side is Side.BUY:
            covered = min(fill.quantity, -before) if before < 0 else _ZERO
            clock.record_buy(fill.quantity - covered)
        self._fills.append(fill)
        volume_used[order.symbol] = used + fill.quantity
        ticket.remaining -= fill.quantity
        ticket.notional += fill.quantity * fill.price
        if ticket.remaining == 0:
            self._finish(ticket, OrderStatus.FILLED, "")
        else:
            ticket.status = OrderStatus.PARTIALLY_FILLED
        self._strategy.on_fill(self._ctx, fill)

    def _venue_allows(self, ticket: _Ticket, clock: SymbolClock) -> bool:
        """Whether the venue lets the order trade in the current bar (may reject it first)."""
        order = ticket.order
        rules = clock.rules
        assert rules is not None
        if not clock.accepts(order.type):
            return False
        if not ticket.checked:
            ticket.checked = True
            reason = rules.check_order(
                order.side, order.quantity, order.limit_price, clock.reference, wide=clock.wide
            )
            if reason:
                self._finish(ticket, OrderStatus.REJECTED, reason)
                return False
        return not (clock.locked_up if order.side is Side.BUY else clock.locked_down)

    def _violation(self, fill: Fill) -> str:
        """Reason the fill breaks a risk rule, or an empty string."""
        before = self._portfolio.position(fill.symbol).quantity
        after = before + fill.signed_quantity
        clock = self._clocks.get(fill.symbol)
        rules = clock.rules if clock is not None else None
        if after < 0 and rules is not None and not rules.allow_short:
            return f"short selling not allowed on {rules.id}"
        if after < 0 and not self._config.allow_short:
            return "short selling disabled"
        if fill.side is Side.SELL and before > 0 and clock is not None and clock.has_locks:
            sold = min(fill.quantity, before)
            sellable = clock.sellable(before)
            if sold > sellable:
                return clock.lock_reason(sold, sellable)
        if abs(after) <= abs(before):
            return ""
        trial = self._portfolio.copy()
        trial.apply(fill)
        if trial.equity <= 0 or self._requirement(trial) > self._config.max_leverage * trial.equity:
            return "leverage limit exceeded"
        return ""

    def _requirement(self, portfolio: Portfolio) -> Decimal:
        """Collateral the book needs: full notional, or ``margin`` x notional for margined rules."""
        total = _ZERO
        for position in portfolio.positions:
            value = abs(portfolio.market_value(position.symbol))
            clock = self._clocks.get(position.symbol)
            margin = None if clock is None or clock.rules is None else clock.rules.margin
            total += value if margin is None else margin * value
        return total

    def _liquidate(self, symbol: str, *, at_end: bool = False) -> bool:
        """Close a delisted symbol's position by a synthetic fill; ``False`` if nothing was held.

        Resting orders of the symbol are cancelled either way."""
        universe = self._config.universe
        assert universe is not None
        spell = universe.delisting(symbol)
        assert spell is not None and spell.end is not None
        for ticket in list(self._pending.values()):
            if ticket.order.symbol == symbol:
                self._finish(ticket, OrderStatus.CANCELLED, "delisted")
        held = self._portfolio.position(symbol).quantity
        if held == 0:
            return False
        price = spell.delist_value
        basis = "delist value"
        if price is None:
            last = self._data.last_bar(symbol, self._ts if at_end else self._ts - 1)
            if last is None:
                return False
            price, basis = last.close, "last close"
        side = Side.SELL if held > 0 else Side.BUY
        order = Order(
            self._next_id,
            symbol,
            side,
            abs(held),
            OrderType.MARKET,
            None,
            TimeInForce.GTC,
            self._ts,
            "delisting",
        )
        self._next_id += 1
        fill = SyntheticFill(order.id, symbol, side, abs(held), price, self._ts)
        self._portfolio.apply(fill)
        self._fills.append(fill)
        self._tickets[order.id] = _Ticket(
            order, _ZERO, abs(held) * price, OrderStatus.FILLED, "delisted"
        )
        self._delist_warnings.append(
            f"{symbol} delisted on {spell.end}: closed {held} at {price} ({basis})"
        )
        self._strategy.on_fill(self._ctx, fill)
        return True

    @staticmethod
    def _lapse(ticket: _Ticket) -> tuple[OrderStatus, str]:
        if ticket.order.tif is TimeInForce.DAY:
            return OrderStatus.EXPIRED, "day order expired"
        return OrderStatus.CANCELLED, f"{ticket.order.tif.value} remainder cancelled"

    def _finish(self, ticket: _Ticket, status: OrderStatus, reason: str) -> None:
        ticket.status = status
        ticket.reason = reason
        del self._pending[ticket.order.id]

    def _halt(self, ts: int) -> None:
        """Account ruin: equity is exhausted, so the run stops and open orders are cancelled."""
        self._ruined_at = ts
        for ticket in list(self._pending.values()):
            self._finish(ticket, OrderStatus.CANCELLED, "account equity exhausted")

    def _warnings(self) -> tuple[str, ...]:
        for ticket in self._pending.values():
            ticket.reason = "unfilled at end of data"
        issues = Counter(
            t.reason for t in self._tickets.values() if t.status is OrderStatus.REJECTED
        )
        warnings = [f"{n} order(s) rejected: {reason}" for reason, n in sorted(issues.items())]
        warnings.extend(self._delist_warnings)
        if self._pending:
            warnings.append(f"{len(self._pending)} order(s) unfilled at end of data")
        if self._ruined_at is not None:
            warnings.append(
                f"equity exhausted at ts_ns={self._ruined_at}; simulation halted at that bar"
            )
        return tuple(warnings)


def run_backtest(
    data: MarketData,
    instruments: Mapping[str, Instrument],
    strategy: Strategy,
    config: BacktestConfig,
) -> BacktestResult:
    """Run ``strategy`` over ``data``; the strategy object is reset through ``on_start``."""
    missing = sorted(set(data.symbols) - set(instruments))
    if missing:
        raise ValueError(f"no instrument for symbols: {', '.join(missing)}")
    if config.benchmark is not None and config.benchmark not in data.symbols:
        raise ValueError(f"benchmark {config.benchmark!r} is not in the data")
    outside = sorted(set(config.markets) - set(data.symbols))
    if outside:
        raise ValueError(f"market rules for symbols not in the data: {', '.join(outside)}")
    for symbol, source in config.markets.items():
        for rules in all_rules(source):
            if instruments[symbol].currency != rules.currency:
                raise ValueError(
                    f"{symbol}: instrument currency {instruments[symbol].currency} does not "
                    f"match {rules.id} ({rules.currency})"
                )
    check_symbols(config.corporate_actions, data.symbols)
    held = {s: instruments[s] for s in data.symbols}
    return _Simulation(data, held, strategy, config).run()
