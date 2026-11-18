"""Event-driven bar backtest engine.

Timing contract: an order created while handling bar ``t`` (``on_start``, ``on_bar``
or ``on_fill``) is first eligible at the next bar of its symbol, so a strategy never
trades on information it could not have had.  Per timestamp the engine (1) executes
eligible pending orders, position-reducing ones first so proceeds fund the rest, (2) marks the
portfolio at the closes, (3) records the state and (4) calls ``Strategy.on_bar``.

Risk rules, checked per fill against a trial copy of the ledger:

* ``max_leverage`` bounds ``gross_exposure / equity``.  A fill that increases the
  absolute position is rejected (the whole order, status ``REJECTED``) if it would
  leave leverage above the bound.  With the default ``1.0`` a long-only book cannot
  borrow, and shorts are limited to the equity they are collateralized by.
  Fills that reduce a position are never rejected.
* ``allow_short=False`` rejects any fill that would leave a negative position.

Orders for a symbol with no bar at a timestamp wait (GTC) or expire (DAY/IOC/FOK).
GTC orders still open after the last bar are reported with reason ``unfilled at end of data``.
If marked equity reaches zero or below the account is ruined: open orders are cancelled and
the run stops at that bar (there is no margin call or liquidation model).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from vietquant.backtest.execution import (
    BarExecutionModel,
    CostModel,
    NoSlippage,
    SlippageModel,
    ZeroCost,
)
from vietquant.backtest.portfolio import Portfolio, Position
from vietquant.backtest.strategy import Context, Strategy
from vietquant.core.domain import (
    Bar,
    Fill,
    Instrument,
    Order,
    OrderStatus,
    OrderType,
    Side,
    TimeInForce,
)
from vietquant.data.bars import MarketData

_ZERO = Decimal(0)


@dataclass(frozen=True, slots=True)
class BacktestConfig:
    initial_cash: Decimal = Decimal(100_000)
    base_currency: str = "USD"
    cost: CostModel = field(default_factory=ZeroCost)
    slippage: SlippageModel = field(default_factory=NoSlippage)
    max_participation: Decimal | None = None
    benchmark: str | None = None
    max_leverage: Decimal = Decimal(1)
    allow_short: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.initial_cash, Decimal) or not self.initial_cash > 0:
            raise ValueError("initial_cash must be a positive Decimal")
        if not isinstance(self.max_leverage, Decimal) or not self.max_leverage > 0:
            raise ValueError("max_leverage must be a positive Decimal")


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

    def update(self, closes: Mapping[str, Decimal]) -> None:
        for symbol, close in closes.items():
            if symbol not in self._symbols:
                continue
            self._first.setdefault(symbol, close)
            self._last[symbol] = close

    @property
    def equity(self) -> Decimal:
        total = self._slice * (len(self._symbols) - len(self._first))
        return total + sum(
            (self._slice * self._last[s] / self._first[s] for s in self._first), _ZERO
        )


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
        self._exchange = BarExecutionModel(config.cost, config.slippage, config.max_participation)
        self._portfolio = Portfolio(config.initial_cash, instruments, config.base_currency)
        bench = (config.benchmark,) if config.benchmark else data.symbols
        self._benchmark = _Benchmark(bench, config.initial_cash)
        self._ctx: Context | None = None
        self._ts = 0
        self._next_id = 1
        self._tickets: dict[int, _Ticket] = {}
        self._pending: dict[int, _Ticket] = {}
        self._fills: list[Fill] = []
        self._records: dict[str, list[tuple[int, float]]] = {}
        self._ruined_at: int | None = None

    # -- OrderSink -----------------------------------------------------------------

    def submit(
        self,
        symbol: str,
        side: Side,
        quantity: Decimal,
        limit_price: Decimal | None,
        tif: TimeInForce,
        tag: str,
    ) -> int:
        order_type = OrderType.MARKET if limit_price is None else OrderType.LIMIT
        order = Order(
            self._next_id, symbol, side, quantity, order_type, limit_price, tif, self._ts, tag
        )
        ticket = _Ticket(order, quantity)
        self._tickets[order.id] = self._pending[order.id] = ticket
        self._next_id += 1
        return order.id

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
        for ts in timeline:
            self._enter(ts)
            self._execute_pending()
            self._mark(ts)
            equity = self._portfolio.equity
            rows.append(
                (
                    equity,
                    self._portfolio.cash,
                    self._portfolio.gross_exposure,
                    self._portfolio.net_exposure,
                )
            )
            weights.append(self._weights(equity))
            bench.append(self._benchmark.equity)
            if equity <= 0:
                self._halt(ts)
                break
            self._strategy.on_bar(self._ctx)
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

    def _mark(self, ts: int) -> None:
        bars = {s: self._data.bar(s, ts) for s in self._data.symbols}
        closes = {s: b.close for s, b in bars.items() if b is not None}
        self._portfolio.mark(closes)
        self._benchmark.update(closes)

    def _weights(self, equity: Decimal) -> dict[str, float]:
        if equity <= 0:
            return {}
        return {
            p.symbol: float(self._portfolio.market_value(p.symbol) / equity)
            for p in self._portfolio.positions
        }

    # -- execution -----------------------------------------------------------------

    def _execute_pending(self) -> None:
        eligible = [t for t in self._pending.values() if t.order.ts_ns < self._ts]
        eligible.sort(key=lambda t: (self._adds_risk(t), t.order.id))
        volume_used: dict[str, Decimal] = {}
        for ticket in eligible:
            if ticket.order.id not in self._pending:
                continue  # cancelled by an on_fill callback earlier in this bar
            bar = self._data.bar(ticket.order.symbol, self._ts)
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
        instrument = self._instruments[order.symbol]
        used = volume_used.get(order.symbol, _ZERO)
        fill = self._exchange.execute(order, ticket.remaining, bar, instrument, used)
        if fill is None:
            return
        reason = self._violation(fill)
        if reason:
            self._finish(ticket, OrderStatus.REJECTED, reason)
            return
        self._portfolio.apply(fill)
        self._fills.append(fill)
        volume_used[order.symbol] = used + fill.quantity
        ticket.remaining -= fill.quantity
        ticket.notional += fill.quantity * fill.price
        if ticket.remaining == 0:
            self._finish(ticket, OrderStatus.FILLED, "")
        else:
            ticket.status = OrderStatus.PARTIALLY_FILLED
        self._strategy.on_fill(self._ctx, fill)

    def _violation(self, fill: Fill) -> str:
        """Reason the fill breaks a risk rule, or an empty string."""
        before = self._portfolio.position(fill.symbol).quantity
        after = before + fill.signed_quantity
        if after < 0 and not self._config.allow_short:
            return "short selling disabled"
        if abs(after) <= abs(before):
            return ""
        trial = self._portfolio.copy()
        trial.apply(fill)
        if trial.equity <= 0 or trial.gross_exposure > self._config.max_leverage * trial.equity:
            return "leverage limit exceeded"
        return ""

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
    universe = {s: instruments[s] for s in data.symbols}
    return _Simulation(data, universe, strategy, config).run()
