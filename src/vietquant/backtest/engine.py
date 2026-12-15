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
the run stops at that bar (without a ``margin`` model there is no margin call or liquidation).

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
  are usable immediately unless ``cash_settlement`` holds them back until the same date.

Corporate actions (opt-in, ``BacktestConfig.corporate_actions``) apply at the first bar dated on or
after the ex-date, before that bar's orders: cash dividends are credited to holders of the
previous close (net of ``dividend_tax``; shorts pay gross), bonus/split shares are added with the
cost basis preserved and fractional shares paid in cash at the ex-date reference price, marks and
benchmark are rescaled, and resting limit orders are cancelled on share-changing actions.  Bonus
shares are credited on the ex-date; with ``CorporateAction.listing_date`` the new shares cannot be
sold before that date (real VN bonus shares list weeks after the ex-date).  Rights issues follow a
policy (``subscribe`` pays the subscription price on the payment date for the new shares, ``sell``
sells the entitlement at its theoretical value, ``lapse``): the price reference drops to the
theoretical ex-rights price and the new shares are locked until ``listing_date``.

Universe (opt-in, ``BacktestConfig.universe``): an order for a symbol that is not listed on its
bar date is rejected with ``"<symbol> not listed on <date>"``.  When a held symbol's final listing
spell ends (the first timeline bar dated on or after ``end``, else the end of the data) the
position is closed by a synthetic fill at the spell's ``delist_value`` (the last close if
``None``; ``0`` is a total loss) with zero fee and tag ``"delisting"``, recorded as a fill and as
an order with reason ``delisted``, and reported in ``warnings``.  ``Context.is_listed``,
``listed`` and ``members`` answer as of the context's date.

Macro (opt-in, ``BacktestConfig.macro``): any object with ``value(name, ts_ns) -> float | None``
and ``names() -> tuple[str, ...]``.  ``Context.macro(name)`` asks it as of the bar close
(``ctx.ts_ns``); the engine never imports the macro package.  ``None`` changes nothing.

Account realism (opt-in; every option defaults to off and then changes nothing, see
``docs/financing.md``): ``financing`` (interest on negative cash, cash interest, borrow fees and
locates, perpetual funding), ``cash_settlement`` (T+n cash with an optional advance fee),
``margin`` (initial margin on admission, warning / call, forced ``margin_call`` orders; with it
ruin liquidates instead of stopping), ``cash_flows`` and ``initial_positions`` (time-weighted
returns through ``BacktestResult.returns``), ``futures`` (daily variation, expiry at the final
settlement price, position limits, rolls), ``foreign`` (FOL room), ``statuses`` (suspended and
restricted stocks) and rights issues.  The cash-flow logic lives in
:class:`~vietquant.backtest.account.BarAccount`.

Order boards and venue faults (opt-in, :mod:`vietquant.backtest.boards`): ``boards`` turns on the
HNX post-close board (``OrderType.PLO``), negotiated put-through orders and a separate odd-lot
board; ``reject_prob`` / ``reject_seed`` make the venue refuse a seeded random share of orders;
``oms="hedging"`` keeps separate long and short legs per symbol (``reduce_only`` closes the
matching leg; leverage and margin see the gross exposure of both legs); ``Context.basket`` places
several legs as one group and, with ``all_or_none``, fills every leg on a bar or none.
"""

from __future__ import annotations

import gc
import os
import threading
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, date, tzinfo
from decimal import ROUND_DOWN, ROUND_FLOOR, Decimal
from typing import Any

from vietquant import diagnostics as diag
from vietquant.backtest import orders as ord_
from vietquant.backtest.account import BarAccount, ForeignAccount
from vietquant.backtest.boards import (
    SPECIAL_TYPES,
    BasketLeg,
    BasketReport,
    BoardRuntime,
    Boards,
    HedgeBook,
    basket_report,
    check_faults,
    rejected,
)
from vietquant.backtest.detail import IntrabarData
from vietquant.backtest.execution import (
    BarExecutionModel,
    CostModel,
    MarketFees,
    NoSlippage,
    SlippageModel,
    SyntheticFill,
    TouchFill,
    ZeroCost,
    on_ladder,
)
from vietquant.backtest.financing import CashSettlement, Financing, LedgerEntry
from vietquant.backtest.futures_lifecycle import FuturesConfig, RollSpec, futures_symbols
from vietquant.backtest.margin import (
    MarginEvent,
    MarginItem,
    MarginPolicy,
    MarginRequest,
    plan_liquidation,
)
from vietquant.backtest.orders import (
    CONDITIONAL_TYPES,
    BarOrder,
    BarPolicy,
    BasketLink,
    Cancel,
    ContingencyManager,
    OrderSpec,
    Reduce,
    Release,
)
from vietquant.backtest.portfolio import Portfolio, Position
from vietquant.backtest.strategy import Context, Strategy
from vietquant.backtest.venue import DAILY_GAP_NS, SymbolClock
from vietquant.core.domain import (
    Bar,
    Contingency,
    ContingencyKind,
    Fill,
    Instrument,
    Liquidity,
    Order,
    OrderStatus,
    OrderType,
    OrderUpdate,
    Side,
    TimeInForce,
    Trail,
    from_ns,
)
from vietquant.data.bars import MarketData
from vietquant.data.corporate import (
    RIGHTS_POLICIES,
    ActionType,
    CorporateAction,
    action_order,
    check_symbols,
    price_factor,
)
from vietquant.data.universe import Universe
from vietquant.markets.base import MarketRules
from vietquant.markets.rulebook import Rulebook, all_rules, latest_rules
from vietquant.markets.vn_status import StatusTimeline

_ZERO = Decimal(0)
_NO_SPEC = OrderSpec()
_PLAIN_TYPES = frozenset({OrderType.MARKET, OrderType.LIMIT, OrderType.AT_OPEN, OrderType.AT_CLOSE})
_RESTING = (TimeInForce.GTC, TimeInForce.GTD)


@dataclass(frozen=True, slots=True)
class BacktestConfig:
    """Run settings.  The account-realism options (``financing``, ``cash_settlement``,
    ``margin``, ``cash_flows``, ``initial_positions``, ``futures``, ``foreign``, ``statuses``,
    ``rights_policy``) are all opt-in; with their defaults a run is exactly the plain engine."""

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
    intrabar: str = "pessimistic"
    emulate_conditional: bool = True
    stop_latency_bars: int = 0
    trail_update: str = "completed"
    fill: TouchFill = field(default_factory=TouchFill)
    type_participation: Mapping[str, Decimal] = field(default_factory=dict)
    slip_types: tuple[str, ...] | None = None
    auction_bps: Decimal = _ZERO
    fill_zero_volume: bool = False
    detail: IntrabarData | None = None
    financing: Financing | None = None
    cash_settlement: CashSettlement | None = None
    margin: MarginPolicy | None = None
    cash_flows: Mapping[date, Decimal] = field(default_factory=dict)
    initial_positions: Mapping[str, tuple[Decimal, Decimal]] = field(default_factory=dict)
    futures: FuturesConfig | None = None
    foreign: ForeignAccount | None = None
    statuses: StatusTimeline | None = None
    rights_policy: str = "subscribe"
    boards: Boards | None = None
    oms: str = "netting"
    reject_prob: float = 0.0
    reject_seed: int = 0
    macro: Any = None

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
        if self.macro is not None and not (
            callable(getattr(self.macro, "value", None))
            and callable(getattr(self.macro, "names", None))
        ):
            raise ValueError("macro must have value(name, ts_ns) and names() methods")
        if self.rounding not in ("round", "reject"):
            raise ValueError("rounding must be 'round' or 'reject'")
        if not isinstance(self.emulate_conditional, bool):
            raise ValueError("emulate_conditional must be a boolean")
        BarPolicy(self.intrabar, self.trail_update, self.stop_latency_bars)  # validates
        if not isinstance(self.dividend_tax, Decimal) or not _ZERO <= self.dividend_tax < 1:
            raise ValueError("dividend_tax must be a Decimal in [0, 1)")
        for action in self.corporate_actions:
            if not isinstance(action, CorporateAction):
                raise ValueError("corporate_actions must be CorporateAction records")
        if self.rights_policy not in RIGHTS_POLICIES:
            raise ValueError(f"rights_policy must be one of {RIGHTS_POLICIES}")
        check_faults(self.reject_prob, self.oms)
        if isinstance(self.reject_seed, bool) or not isinstance(self.reject_seed, int):
            raise ValueError("reject_seed must be an integer")
        for name, kind in (
            ("financing", Financing),
            ("cash_settlement", CashSettlement),
            ("margin", MarginPolicy),
            ("futures", FuturesConfig),
            ("foreign", ForeignAccount),
            ("statuses", StatusTimeline),
            ("boards", Boards),
        ):
            value = getattr(self, name)
            if value is not None and not isinstance(value, kind):
                raise ValueError(f"{name} must be a {kind.__name__}")
        for day, amount in self.cash_flows.items():
            if (
                not isinstance(day, date)
                or not isinstance(amount, Decimal)
                or not amount.is_finite()
            ):
                raise ValueError("cash_flows must map dates to finite Decimal amounts")
        for symbol, held in self.initial_positions.items():
            if (
                not isinstance(held, tuple)
                or len(held) != 2
                or not all(isinstance(v, Decimal) and v.is_finite() for v in held)
                or not held[1] > 0
            ):
                raise ValueError(
                    f"initial_positions[{symbol!r}] must be (quantity, cost) Decimals, cost > 0"
                )


@dataclass(frozen=True, slots=True)
class OrderRecord:
    """Final state of one order.  ``order`` carries the submitted spec (trigger, trail, expiry,
    contingency; a modified order shows its latest values), ``history`` every state transition
    with its reason, ``emulated`` whether the engine held it client-side for a venue without the
    native type, and ``level`` the last trigger level a trailing stop had."""

    order: Order
    status: OrderStatus
    filled_quantity: Decimal
    avg_price: Decimal | None
    reason: str
    history: tuple[OrderUpdate, ...] = ()
    emulated: bool = False
    level: Decimal | None = None


@dataclass(frozen=True, slots=True, eq=False)
class BacktestResult:
    """Result of one run.  ``flows`` (net external cash flow booked at each timestamp),
    ``unsettled`` (sale proceeds not yet settled), ``ledger`` (every financing / funding /
    variation / flow cash entry) and ``margin_events`` are empty unless the matching option is
    on.  ``zero_volume_refused`` counts, per symbol, the fill attempts refused on bars with volume
    0 and ``volume_unknown`` lists the symbols whose bars never showed any volume (their
    zero-volume bars were filled); see :class:`~vietquant.backtest.execution.ZeroVolumeGuard`."""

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
    flows: tuple[Decimal, ...] = ()
    unsettled: tuple[Decimal, ...] = ()
    ledger: tuple[LedgerEntry, ...] = ()
    margin_events: tuple[MarginEvent, ...] = ()
    baskets: tuple[BasketReport, ...] = ()
    hedge_legs: tuple[tuple[str, Decimal, Decimal], ...] = ()
    zero_volume_refused: Mapping[str, int] = field(default_factory=dict)
    volume_unknown: tuple[str, ...] = ()

    def returns(self) -> list[float]:
        """Per-bar returns of the equity curve.  Without external cash flows these are simple
        returns; with them they are time-weighted (:func:`vietquant.analytics.twr_returns`), so a
        deposit or withdrawal is never performance."""
        values = [float(v) for v in self.equity]
        if not any(self.flows):
            return [b / a - 1.0 for a, b in zip(values, values[1:], strict=False)]
        from vietquant.analytics import twr_returns

        return twr_returns(values, [float(f) for f in self.flows])

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form: Decimals as strings, enums as values."""
        out: dict[str, Any] = {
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
        if self.zero_volume_refused:
            out["zero_volume_refused"] = dict(self.zero_volume_refused)
        if self.volume_unknown:
            out["volume_unknown"] = list(self.volume_unknown)
        if self.flows:
            out["flows"] = _strs(self.flows)
        if self.unsettled:
            out["unsettled"] = _strs(self.unsettled)
        if self.ledger:
            out["ledger"] = [
                {
                    "ts_ns": e.ts_ns,
                    "kind": e.kind,
                    "amount": str(e.amount),
                    "symbol": e.symbol,
                    "detail": e.detail,
                }
                for e in self.ledger
            ]
        if self.margin_events:
            out["margin_events"] = [
                {
                    "ts_ns": m.ts_ns,
                    "kind": m.kind,
                    "equity": str(m.equity),
                    "requirement": str(m.requirement),
                    "detail": m.detail,
                }
                for m in self.margin_events
            ]
        if self.baskets:
            out["baskets"] = [b.to_dict() for b in self.baskets]
        if self.hedge_legs:
            out["hedge_legs"] = [
                {"symbol": s, "long": str(a), "short": str(b)} for s, a, b in self.hedge_legs
            ]
        return out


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


def _trail_dict(t: Trail | None) -> dict[str, Any] | None:
    if t is None:
        return None
    return {
        "kind": t.kind.value,
        "offset": str(t.offset),
        "activation": None if t.activation is None else str(t.activation),
        "limit_offset": str(t.limit_offset),
    }


def _record_dict(r: OrderRecord) -> dict[str, Any]:
    o = r.order
    c = o.contingency
    out: dict[str, Any] = {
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
    extended = (
        o.type not in _PLAIN_TYPES
        or o.post_only
        or o.reduce_only
        or c is not None
        or o.expire_ts_ns is not None
        or r.emulated
    )
    if extended:  # plain orders keep their historical keys exactly
        out.update(
            {
                "trigger_price": None if o.trigger_price is None else str(o.trigger_price),
                "trail": _trail_dict(o.trail),
                "level": None if r.level is None else str(r.level),
                "post_only": o.post_only,
                "reduce_only": o.reduce_only,
                "expire_ts_ns": o.expire_ts_ns,
                "contingency": None
                if c is None
                else {
                    "kind": c.kind.value,
                    "group_id": c.group_id,
                    "parent_id": c.parent_id,
                    "release": c.release,
                },
                "emulated": r.emulated,
                "history": [
                    {
                        "ts_ns": h.ts_ns,
                        "status": h.status.value,
                        "filled_quantity": str(h.filled_quantity),
                        "reason": h.reason,
                    }
                    for h in r.history
                ],
            }
        )
    return out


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


class _Benchmark:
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
        self._exchange = BarExecutionModel(
            cost,
            config.slippage,
            config.max_participation,
            replace(config.fill),  # the queue policy keeps per-order state: one copy per run
            config.type_participation,
            config.slip_types,
            config.auction_bps,
            config.fill_zero_volume,
        )
        margined = (
            frozenset()
            if config.futures is None
            else futures_symbols(config.markets, config.futures)
        )
        self._portfolio = Portfolio(
            config.initial_cash, instruments, config.base_currency, margined
        )
        bench = (config.benchmark,) if config.benchmark else data.symbols
        self._benchmark = _Benchmark(bench, config.initial_cash)
        self._ctx: Context | None = None
        self.time_state: Any = None  # StrategyTime's TimeState, set in run() (Context reads it)
        # [symbol, rows, number of rows, cursor]: each symbol's cursor only ever moves forward
        self._walk = [[s, data.rows(s), len(data.rows(s)), 0] for s in data.symbols]
        self._bars: dict[str, Bar] = {}  # bars closing at the current timestamp
        self._ts = 0
        self._next_id = 1
        self._tickets: dict[int, _Ticket] = {}
        self._ladders: dict[tuple[str, Any], Instrument] = {}
        self._pending: dict[int, _Ticket] = {}
        self._policy = BarPolicy(config.intrabar, config.trail_update, config.stop_latency_bars)
        self._contingency: ContingencyManager[int] = ContingencyManager()
        self._linked = False  # any contingency link registered
        self._gtd: set[int] = set()
        self._trailing: dict[int, _Ticket] = {}
        self._prio = 0
        self._groups = 0
        self._fills: list[Fill] = []
        self._records: dict[str, list[tuple[int, float]]] = {}
        self._ruined_at: int | None = None
        self._delist_at: dict[int, list[str]] = {}
        self._delist_end: list[str] = []
        self._delist_warnings: list[str] = []
        self._plan_delistings()
        self._actions: dict[str, list[CorporateAction]] = {}
        for action in sorted(config.corporate_actions, key=action_order):
            self._actions.setdefault(action.symbol, []).append(action)
        self._acct: BarAccount | None = None
        self._rights_possible = any(a.type is ActionType.RIGHTS for a in config.corporate_actions)
        self._tz_all = self._tz_of(None)
        self._today = date.min
        self._fprio = 0  # forced orders (margin_call) run before every other order
        self._rights_due: list[tuple[CorporateAction, Decimal, str]] = []
        self._rights_warnings: list[str] = []
        self._futures_warnings: list[str] = []
        self._margin_state = "ok"
        self._roll_at: dict[int, list[RollSpec]] = {}
        self._boards = BoardRuntime(config.boards, self._exchange)
        self._hedge = HedgeBook() if config.oms == "hedging" else None
        self._baskets: dict[str, list[int]] = {}
        self._basket_links: dict[str, BasketLink] = {}
        for symbol, (quantity, cost_basis) in sorted(config.initial_positions.items()):
            self._portfolio.seed_position(symbol, quantity, cost_basis)
        if self._hedge is not None:
            for symbol, (quantity, cost_basis) in sorted(config.initial_positions.items()):
                self._hedge.seed(symbol, quantity, cost_basis)
        if (
            config.financing is not None
            or config.cash_settlement is not None
            or config.margin is not None
            or config.futures is not None
            or config.foreign is not None
            or config.cash_flows
        ):
            self._acct = BarAccount(
                config,
                self._portfolio,
                instruments,
                self._rules_of,
                margined,
            )
        if config.futures is not None:
            self._plan_rolls()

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
            statuses = None
            if (
                config.statuses is not None
                and source is not None
                and config.statuses.spells(symbol)
            ):
                statuses = lambda day, s=symbol: config.statuses.status_on(s, day)  # noqa: E731
            clocks[symbol] = SymbolClock(
                None if source is None else latest_rules(source),
                self._daily,
                book=source if isinstance(source, Rulebook) else None,
                new_listing=new_listing,
                statuses=statuses,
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

    def macro_provider(self) -> Any:
        """The configured macro feed (``BacktestConfig.macro``), or ``None``."""
        return self._config.macro

    def _rules_of(self, symbol: str) -> MarketRules | None:
        """Rules in force for ``symbol`` now (``None`` for an unruled symbol)."""
        clock = self._clocks.get(symbol)
        return None if clock is None else clock.rules

    def _priced(self, instrument: Instrument, clock: SymbolClock | None) -> Instrument:
        """``instrument`` as the fill models see it: for a ruled symbol, prices snap to the tick
        ladder in force (not to the flat ``Instrument.tick_size`` that sizes orders)."""
        rules = None if clock is None else clock.rules
        if rules is None:
            return instrument
        key = (instrument.symbol, rules.ticks, rules.lot_size)
        found = self._ladders.get(key)
        if found is None:
            found = self._ladders[key] = on_ladder(instrument, rules.ticks, rules.lot_size)
        return found

    def _plan_rolls(self) -> None:
        """Trigger timestamp of each roll: the last timeline bar before the roll date."""
        futures = self._config.futures
        assert futures is not None
        timeline = self._data.timeline
        tz = self._tz_all
        for spec in futures.roll:
            for symbol in (spec.from_symbol, spec.to_symbol):
                if symbol not in self._data.symbols:
                    raise ValueError(f"roll {spec.day}: no data for {symbol}")
            previous = None
            for ts in timeline:
                if self._local_date(ts, tz) >= spec.day:
                    break
                previous = ts
            else:
                continue  # the roll date is after the data: nothing to do
            if previous is None:
                self._futures_warnings.append(
                    f"roll {spec.from_symbol} -> {spec.to_symbol} on {spec.day} precedes the data"
                )
                continue
            self._roll_at.setdefault(previous, []).append(spec)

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
        spec: OrderSpec | None = None,
    ) -> int:
        if limit_price is not None and order_type in (OrderType.MARKET, OrderType.LIMIT):
            order_type = OrderType.LIMIT
        spec = spec or _NO_SPEC
        trigger = spec.trigger_price
        reason, emulated = "", False
        clock = self._clocks.get(symbol)
        rules = None if clock is None else clock.rules
        if rules is not None:
            quantity, limit_price, trigger, reason = self._conform(
                rules, side, quantity, limit_price, trigger, order_type
            )
            if not reason:
                reason, emulated = self._venue_type(rules, order_type, spec)
        if not reason and (order_type in SPECIAL_TYPES or self._boards.active):
            reason = self._boards.entry_issue(order_type, quantity, rules)
        if not reason and spec.basket is not None:
            reason = self._basket_issue(order_type, spec)
        order = Order(
            self._next_id,
            symbol,
            side,
            quantity,
            order_type,
            limit_price,
            tif,
            self._ts,
            tag,
            trigger,
            spec.trail,
            spec.post_only,
            spec.reduce_only,
            spec.expire_ts_ns,
            spec.contingency,
        )
        if not reason and self._config.reject_prob:
            if rejected(self._config.reject_prob, self._config.reject_seed, order.id, self._ts):
                reason = "rejected by the venue (reject_prob)"
        self._prio += 1
        ticket = _Ticket(
            order,
            quantity,
            prio=self._prio,
            ready_ts=self._ts,
            trail_since=self._ts + 1,
            nominal=quantity,
            basket=spec.basket,
        )
        ticket.history.append((self._ts, OrderStatus.SUBMITTED, "", _ZERO))
        self._tickets[order.id] = ticket
        self._next_id += 1
        if spec.basket is not None:
            self._join_basket(order.id, spec.basket)
        if reason:
            ticket.status, ticket.reason = OrderStatus.REJECTED, reason
            ticket.history.append((self._ts, OrderStatus.REJECTED, reason, _ZERO))
            return order.id

        self._pending[order.id] = ticket
        c = order.contingency
        if (
            order_type in CONDITIONAL_TYPES
            or order_type is OrderType.MTL
            or order.post_only
            or order.reduce_only
            or spec.wait_bars
            or (c is not None and c.parent_id is not None)
        ):
            ticket.bo = BarOrder(order, emulated, wait_bars=spec.wait_bars)
        if emulated:
            assert rules is not None
            self._log(
                ticket,
                OrderStatus.EMULATED,
                f"held client-side: {rules.id} has no native {order_type.value} order",
            )
        if tif is TimeInForce.GTD:
            self._gtd.add(order.id)
        if c is not None:
            self._linked = True
            self._contingency.register(order.id, c)
            if c.parent_id is not None:
                self._hold(ticket, c.parent_id)
        if order_type in ord_.TRAILING_TYPES:
            self._trailing[order.id] = ticket
            if not ticket.held:
                last = self._data.last_bar(symbol, self._ts)
                assert ticket.bo is not None
                ord_.init_trail(
                    order,
                    ticket.bo.cond,
                    self._priced(self._instruments[symbol], clock),
                    None if last is None else last.close,
                )
        return order.id

    def _hold(self, ticket: _Ticket, parent_id: int | str) -> None:
        """Make a contingent child wait for its parent (or end it if the parent already ended)."""
        parent = self._tickets.get(parent_id) if isinstance(parent_id, int) else None
        if parent is None:
            self._finish(ticket, OrderStatus.REJECTED, f"unknown parent order {parent_id}")
            return
        if parent.status.is_terminal:
            filled = parent.order.quantity - parent.remaining
            if filled > 0:
                self._apply(self._contingency.on_terminal(parent.order.id, "ended", filled))
            else:
                self._finish(
                    ticket,
                    OrderStatus.CANCELLED,
                    f"parent {parent_id} {parent.status.value} before any fill",
                )
            return
        ticket.held = True
        self._log(ticket, OrderStatus.HELD, f"waiting for parent {parent_id} to fill")

    def _venue_type(self, rules: MarketRules, kind: OrderType, spec: OrderSpec) -> tuple[str, bool]:
        """``(reject reason, emulated)`` for an order type the venue may not list."""
        name = spec.venue_type or ord_.venue_name(kind)
        if name is None:
            return "", False
        conditional = kind in CONDITIONAL_TYPES
        reason = rules.check_order_type(
            name, emulate=conditional and self._config.emulate_conditional
        )
        if reason:
            return reason, False
        return "", conditional and not rules.supports_order_type(name)

    def _conform(
        self,
        rules: MarketRules,
        side: Side,
        quantity: Decimal,
        limit: Decimal | None,
        trigger: Decimal | None = None,
        kind: OrderType = OrderType.MARKET,
    ) -> tuple[Decimal, Decimal | None, Decimal | None, str]:
        """Round quantity down to lots and snap limit and trigger to the ladder
        (``rounding="round"``).  A negotiated order keeps single-share sizes and snaps its agreed
        price to the negotiated step instead of the board's ladder."""
        if self._config.rounding == "reject":
            return quantity, limit, trigger, ""
        lot = rules.lot_size
        if kind is OrderType.NEGOTIATED and self._boards.boards.negotiated is not None:
            if limit is not None:
                limit = self._boards.snap_negotiated(limit)
                if limit <= 0:
                    return quantity, limit, trigger, "price rounds to zero on the negotiated step"
            return quantity, limit, trigger, ""
        if quantity >= lot:  # board lots: round down; odd lots (below one lot) pass if allowed
            quantity = (quantity / lot).to_integral_value(rounding=ROUND_FLOOR) * lot
        elif not rules.odd_lot_allowed:
            return quantity, limit, trigger, f"quantity {quantity} is below one lot ({lot})"
        if limit is not None:
            snapped = rules.ticks.round(limit, side)
            if snapped <= 0:
                return (
                    quantity,
                    limit,
                    trigger,
                    f"limit price {limit} rounds to zero on the tick ladder",
                )
            limit = snapped
        if trigger is not None:
            snapped = rules.ticks.round(trigger, side)
            if snapped <= 0:
                return (
                    quantity,
                    limit,
                    trigger,
                    f"trigger price {trigger} rounds to zero on the tick ladder",
                )
            trigger = snapped
        return quantity, limit, trigger, ""

    def cancel(self, order_id: int) -> bool:
        ticket = self._pending.get(order_id)
        if ticket is None:
            return False
        self._finish(ticket, OrderStatus.CANCELLED, "cancelled by strategy")
        return True

    def link(self, kind: ContingencyKind, order_ids: tuple[int, ...]) -> str:
        """Make open orders an OCO / OUO group; returns the group id."""
        tickets = []
        for order_id in order_ids:
            ticket = self._pending.get(order_id)
            if ticket is None:
                raise ValueError(f"order {order_id} is not open")
            tickets.append(ticket)
        self._groups += 1
        group = f"G{self._groups}"
        self._contingency.link(kind, list(order_ids), group)
        self._linked = True
        for ticket in tickets:
            c = ticket.order.contingency
            parent = None if c is None else c.parent_id
            release = "on_fill" if c is None else c.release
            self._set_order(
                ticket,
                replace(ticket.order, contingency=Contingency(kind, group, parent, release)),
            )
            self._log(ticket, ticket.status, f"linked into {kind.value} group {group}", False)
        return group

    def modify(
        self,
        order_id: int,
        *,
        limit_price: Decimal | None = None,
        quantity: Decimal | None = None,
        trigger_price: Decimal | None = None,
    ) -> bool:
        """Amend an open order.  The venue's lot and tick conformity applies immediately and its
        band / cap check runs again at the next bar; the order loses its queue priority (it runs
        after every order already working) and is next eligible at the next bar."""
        ticket = self._pending.get(order_id)
        if ticket is None:
            return False
        order = ticket.order
        bo = ticket.bo
        work = bo.work if bo is not None else None

        def refuse(why: str) -> bool:
            self._log(ticket, ticket.status, f"modify rejected: {why}", False)
            return False

        if limit_price is not None and not (
            order.type in (OrderType.LIMIT, OrderType.STOP_LIMIT, OrderType.LIT)
            or (work is not None and work.limit_price is not None)
        ):
            return refuse(f"a {order.type.value} order has no limit price")
        if trigger_price is not None:
            if order.type not in ord_.STOP_TYPES | ord_.TOUCH_TYPES:
                return refuse(f"a {order.type.value} order has no trigger price")
            if bo is not None and bo.triggered:
                return refuse("the order is already triggered")
        filled = order.quantity - ticket.remaining
        new_quantity = order.quantity if quantity is None else quantity
        if new_quantity <= filled:
            return refuse(f"quantity {new_quantity} does not exceed the filled quantity {filled}")
        new_limit = order.limit_price if limit_price is None else limit_price
        new_trigger = order.trigger_price if trigger_price is None else trigger_price
        clock = self._clocks.get(order.symbol)
        rules = None if clock is None else clock.rules
        if rules is not None:
            new_quantity, new_limit, new_trigger, why = self._conform(
                rules, order.side, new_quantity, new_limit, new_trigger
            )
            if why:
                return refuse(why)
        try:
            amended = replace(
                order, quantity=new_quantity, limit_price=new_limit, trigger_price=new_trigger
            )
        except ValueError as exc:
            return refuse(str(exc))
        if new_quantity != order.quantity and self._acct is not None and self._acct.rooms:
            why = self._acct.amend_room(order.id, order.symbol, new_quantity)
            if why:
                return refuse(why)
        parts = []
        if new_quantity != order.quantity:
            parts.append(f"quantity {order.quantity} -> {new_quantity}")
        if new_limit != order.limit_price:
            parts.append(f"limit {order.limit_price} -> {new_limit}")
        if new_trigger != order.trigger_price:
            parts.append(f"trigger {order.trigger_price} -> {new_trigger}")
        if work is not None and work.limit_price is not None and limit_price is not None:
            assert bo is not None
            bo.work = replace(work, quantity=new_quantity, limit_price=new_limit)
            parts.append(f"working limit -> {new_limit}")
        elif work is not None and quantity is not None:
            assert bo is not None
            bo.work = replace(work, quantity=new_quantity)
        ticket.remaining = new_quantity - filled
        ticket.nominal = new_quantity
        self._set_order(ticket, amended)
        self._prio += 1
        ticket.prio = self._prio
        ticket.ready_ts = max(ticket.ready_ts, self._ts)
        ticket.checked = False
        self._log(
            ticket,
            ticket.status,
            "modified: " + (", ".join(parts) or "no change") + "; queue priority lost",
            False,
        )
        return True

    def open_orders(self, symbol: str | None) -> tuple[Order, ...]:
        return tuple(
            t.order for t in self._pending.values() if symbol is None or t.order.symbol == symbol
        )

    def working_quantity(self, symbol: str) -> Decimal:
        """Signed remaining quantity of resting plain entry orders (market, limit and auction
        orders that are neither reduce-only, contingent nor engine-generated)."""
        total = _ZERO
        for t in self._pending.values():
            o = t.order
            if (
                o.symbol == symbol
                and o.type in _PLAIN_TYPES
                and not o.reduce_only
                and o.contingency is None
                and o.tag not in ("margin_call", "roll")
            ):
                total += o.side.sign * t.remaining
        return total

    # -- order bookkeeping ---------------------------------------------------------

    def _set_order(self, ticket: _Ticket, order: Order) -> None:
        ticket.order = order
        if ticket.bo is not None:
            ticket.bo.order = order

    def _log(
        self,
        ticket: _Ticket,
        status: OrderStatus,
        reason: str = "",
        set_status: bool = True,
        at: int | None = None,
    ) -> None:
        """Append a transition to the order's history (and make it the status if asked)."""
        filled = ticket.order.quantity - ticket.remaining
        ticket.history.append((self._ts if at is None else at, status, reason, filled))
        if set_status:
            ticket.status = status

    def _notes(self, ticket: _Ticket, notes: tuple[ord_.Note, ...]) -> None:
        for status, reason in notes:
            self._log(ticket, status, reason, status is not OrderStatus.ACCEPTED)

    def _apply(self, actions: list, reference: Decimal | None = None) -> None:
        """Carry out the cancels, reductions and releases the contingency manager asked for."""
        for action in actions:
            ticket = self._pending.get(action.id)
            if ticket is None:
                continue
            if isinstance(action, Cancel):
                self._finish(ticket, OrderStatus.CANCELLED, action.reason)
            elif isinstance(action, Reduce):
                self._reduce(ticket, action)
            elif isinstance(action, Release):
                self._release(ticket, action, reference)

    def _resize(self, ticket: _Ticket, total: Decimal) -> None:
        filled = ticket.order.quantity - ticket.remaining
        self._set_order(ticket, replace(ticket.order, quantity=total))
        ticket.remaining = total - filled

    def _reduce(self, ticket: _Ticket, action: Reduce) -> None:
        if action.by >= ticket.remaining:
            self._finish(ticket, OrderStatus.CANCELLED, f"{action.reason}: reduced to zero")
            return
        self._resize(ticket, ticket.order.quantity - action.by)
        ticket.reduced += action.by
        ticket.nominal -= action.by
        self._log(ticket, ticket.status, f"{action.reason}: reduced by {action.by}", False)

    def _release(self, ticket: _Ticket, action: Release, reference: Decimal | None) -> None:
        target = min(ticket.nominal, action.cap)
        filled = ticket.order.quantity - ticket.remaining
        if not ticket.held:  # an already released child follows its parent's partial fills
            total = max(target, filled)
            if total > filled and total != ticket.order.quantity:
                self._resize(ticket, total)
                self._log(ticket, ticket.status, f"{action.reason}: sized to {total}", False)
            return
        ticket.held = False
        if target <= 0:
            self._finish(ticket, OrderStatus.CANCELLED, f"{action.reason}: nothing to protect")
            return
        if target != ticket.order.quantity:
            self._resize(ticket, target)
        ticket.ready_ts = self._ts
        ticket.trail_since = self._ts
        self._log(ticket, OrderStatus.RELEASED, f"{action.reason}: sized to {target}")
        bo = ticket.bo
        if bo is not None and bo.order.type in ord_.TRAILING_TYPES:
            if reference is None:
                last = self._data.last_bar(ticket.order.symbol, self._ts)
                reference = None if last is None else last.close
            instrument = self._instruments[ticket.order.symbol]
            ord_.init_trail(
                bo.order,
                bo.cond,
                self._priced(instrument, self._clocks.get(ticket.order.symbol)),
                reference,
            )

    def record(self, ts_ns: int, values: Mapping[str, float]) -> None:
        for name, value in values.items():
            self._records.setdefault(name, []).append((ts_ns, value))

    # -- run -----------------------------------------------------------------------

    def run(self) -> BacktestResult:
        timeline = self._data.timeline
        self._enter(timeline[0])
        self.time_state = self._strategy._vq_start(self._ctx)
        self._strategy.on_start(self._ctx)
        rows: list[tuple[Decimal, ...]] = []
        weights: list[dict[str, float]] = []
        bench: list[Decimal] = []
        portfolio = self._portfolio
        acct = self._acct
        dated = acct is not None or self._rights_possible
        # Per-bar hot path: everything that never changes during the run is bound once.
        add_row, add_weights, add_bench = rows.append, weights.append, bench.append
        data, instruments = self._data, self._instruments
        pending, trailing = self._pending, self._trailing
        delist_at, roll_at = self._delist_at, self._roll_at
        clocks, hedge, strategy = self._clocks, self._hedge, self._strategy
        benchmark_equity = self._benchmark
        exposures, weights_of = portfolio.exposures, self._weights
        load_bars, mark = self._load_bars, self._mark
        before_bar = self.time_state.before_bar
        on_bar = _timed_on_bar(strategy.on_bar) if diag.enabled() else strategy.on_bar
        margined = acct is not None and acct.margin is not None
        for index, ts in enumerate(timeline):
            self._ts = ts
            self._ctx = ctx = Context(ts, data, instruments, portfolio, self)
            closes = load_bars(ts)
            if dated:
                self._today = self._local_date(ts, self._tz_all)
            if acct is not None:
                acct.begin_bar(ts, self._today, closes)
            if clocks:
                self._begin_bar()
            if self._rights_due:
                self._pay_rights()
            if delist_at:
                for symbol in delist_at.get(ts, ()):
                    self._liquidate(symbol)
            if pending:
                self._execute_pending()
            if trailing:
                self._fold_trailing()
            mark(closes)
            if acct is not None:
                self._close_of_day(index, ts)
            equity, gross, net, values = exposures()
            if hedge is not None:
                gross += self._overlap_value()
            add_row((equity, portfolio.cash, gross, net))
            add_weights(weights_of(equity, values))
            add_bench(benchmark_equity.equity)
            if margined:
                self._margin_step(ts, equity)
            if equity <= 0:
                if acct is None or acct.margin is None or not portfolio.positions:
                    self._halt(ts)
                    break
                continue  # margin model: the forced liquidation is pending; no new decisions
            before_bar(ctx)
            on_bar(ctx)
            if roll_at:
                self._roll(ts)
        if self._ruined_at is None and self._delist_end:
            closed = [self._liquidate(symbol, at_end=True) for symbol in self._delist_end]
            if any(closed):  # the last recorded state predates the liquidation
                equity, gross, net, values = portfolio.exposures()
                rows[-1] = (equity, portfolio.cash, gross, net)
                weights[-1] = self._weights(equity, values)
        self._strategy.on_end(self._ctx)
        equity, cash, gross, net = (tuple(col) for col in zip(*rows, strict=True))
        warnings = self._warnings()
        n = len(rows)
        diag.count(__name__, "bars", n)
        diag.count(__name__, "fills", len(self._fills))
        return BacktestResult(
            timestamps=timeline[:n],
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
            flows=tuple(acct.flows[:n]) if acct is not None and self._config.cash_flows else (),
            unsettled=tuple(acct.unsettled[:n])
            if acct is not None and self._config.cash_settlement is not None
            else (),
            ledger=() if acct is None else tuple(acct.ledger),
            margin_events=() if acct is None else tuple(acct.margin_events),
            baskets=self._basket_reports(),
            hedge_legs=self._hedge_legs(),
            zero_volume_refused=dict(self._exchange.guard.refused),
            volume_unknown=tuple(sorted(self._exchange.guard.unknown)),
        )

    def release(self) -> None:
        """Drop the references that tie the finished run into reference cycles, so the run's
        objects are freed by reference counting instead of waiting for a full garbage collection
        (the engine and its contexts point at each other)."""
        self._ctx = None

    def _enter(self, ts: int) -> None:
        self._ts = ts
        self._ctx = Context(ts, self._data, self._instruments, self._portfolio, self)

    def _load_bars(self, ts: int) -> dict[str, Decimal]:
        """Bars closing exactly at ``ts`` (each symbol's cursor only ever moves forward); returns
        their closes by symbol."""
        bars: dict[str, Bar] = {}
        closes: dict[str, Decimal] = {}
        observe = self._exchange.guard.observe
        for walk in self._walk:
            i = walk[3]
            if i < walk[2]:
                bar = walk[1][i]
                if bar.ts_ns == ts:
                    symbol = walk[0]
                    bars[symbol] = bar
                    closes[symbol] = bar.close
                    observe(symbol, bar.volume)
                    walk[3] = i + 1
        self._bars = bars
        return closes

    def _mark(self, closes: dict[str, Decimal]) -> None:
        self._portfolio.mark_bar_closes(closes)
        self._benchmark.update(closes)

    @staticmethod
    def _weights(equity: Decimal, values: list[tuple[str, Decimal]]) -> dict[str, float]:
        if equity <= 0 or not values:
            return {}
        return {symbol: float(value / equity) for symbol, value in values}

    # -- venue state and corporate actions -------------------------------------------

    def _begin_bar(self) -> None:
        bars = self._bars
        for symbol, clock in self._clocks.items():
            bar = bars.get(symbol)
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
        if action.type is ActionType.RIGHTS:
            self._register_rights(action, quantity)
        elif quantity != 0:
            portfolio.scale_position(symbol, action.share_ratio, reference)
            if action.listing_date is not None:
                added = portfolio.position(symbol).quantity - quantity
                clock.lock_until_listed(action.listing_date, added)
        for ticket in list(self._pending.values()):
            if ticket.order.symbol != symbol:
                continue
            working = ticket.bo.effective if ticket.bo is not None else ticket.order
            if working.type is OrderType.LIMIT:  # also the resting remainder of a stop-limit / MTL
                what = "limit order"
            elif ticket.order.type in CONDITIONAL_TYPES and not (
                ticket.bo is not None and ticket.bo.triggered
            ):
                what = f"{ticket.order.type.value} order"
            else:
                continue
            self._finish(
                ticket,
                OrderStatus.CANCELLED,
                f"{what} cancelled at {action.type.value} ex-date",
            )

    # -- execution -----------------------------------------------------------------

    def _execute_pending(self) -> None:
        ts = self._ts
        if self._gtd:
            self._expire_gtd()
        detail = self._config.detail
        if detail is None:
            steps = [self._bars]
        else:
            data = self._data
            steps = detail.steps(
                self._bars,
                lambda s: None if (b := data.last_bar(s, ts - 1)) is None else b.ts_ns,
            )
        closing_step: dict[str, int] = {}  # with detail: the step an at-close order trades in
        if detail is not None:
            for k, step in enumerate(steps):
                closing_step.update(dict.fromkeys(step, k))
        for k, step in enumerate(steps):
            last = k == len(steps) - 1
            eligible = [t for t in self._pending.values() if t.ready_ts < ts and not t.held]
            eligible = self._ranked(eligible, step)
            volume_used: dict[str, Decimal] = {}  # a finer bar's volume cap restarts per step
            baskets: set[str] = set()
            for ticket in eligible:
                if ticket.order.id not in self._pending or ticket.ready_ts >= ts:
                    continue  # cancelled or amended by a callback earlier in this bar
                link = ticket.basket
                if link is not None and link.all_or_none:
                    if link.group_id not in baskets:  # the group runs once, at its first leg
                        baskets.add(link.group_id)
                        self._run_basket(link, step, volume_used, ts)
                else:
                    bar = step.get(ticket.order.symbol)
                    if bar is not None and (
                        ticket.order.type is not OrderType.AT_CLOSE
                        or detail is None
                        or closing_step[ticket.order.symbol] == k
                    ):
                        self._attempt(ticket, bar, volume_used)
                if last and ticket.order.id in self._pending and ticket.order.tif not in _RESTING:
                    self._finish(ticket, *self._lapse(ticket))

    def _ranked(self, eligible: list[_Ticket], step: Mapping[str, Bar]) -> list[_Ticket]:
        """Position-reducing orders first, then by priority; the members of a contingency group
        share their slots but act in the intrabar policy's order."""
        if len(eligible) < 2:  # nothing to order (the key functions have no side effects)
            return eligible
        if not self._linked:
            eligible.sort(key=lambda t: (self._adds_risk(t), t.prio))
            return eligible
        policy = self._policy.intrabar

        def rank(ticket: _Ticket) -> tuple:
            bar = step.get(ticket.order.symbol)
            if bar is None:
                return (9, 0, 9, ticket.prio)
            bo = ticket.bo
            work = ticket.order if bo is None else bo.effective
            return (
                *ord_.intrabar_rank(work, None if bo is None else bo.cond, bar, policy),
                ticket.prio,
            )

        return ord_.sequence(
            eligible,
            lambda t: (self._adds_risk(t), t.prio),
            lambda t: ord_.group_id(t.order),
            rank,
        )

    def _expire_gtd(self) -> None:
        """End good-till-date orders whose expiry time has passed (a bar closing exactly at the
        expiry still trades; the history records the exact expiry timestamp)."""
        for order_id in sorted(self._gtd):
            ticket = self._pending.get(order_id)
            if ticket is None:
                self._gtd.discard(order_id)
                continue
            expiry = ticket.order.expire_ts_ns
            assert expiry is not None
            if self._ts > expiry:
                self._finish(ticket, OrderStatus.EXPIRED, f"gtd order expired at {expiry}", expiry)

    def _adds_risk(self, ticket: _Ticket) -> bool:
        """True if filling the order in full would enlarge the symbol's absolute position (under
        ``oms="hedging"``: if it is not a ``reduce_only`` order)."""
        if self._hedge is not None:
            return not ticket.order.reduce_only
        held = self._portfolio.position(ticket.order.symbol).quantity
        sign = ticket.order.side.sign
        return abs(held + sign * ticket.remaining) > abs(held)

    @property
    def hedging(self) -> bool:
        """Whether positions are kept as separate long and short legs (``oms="hedging"``)."""
        return self._hedge is not None

    def legs(self, symbol: str) -> tuple[Decimal, Decimal]:
        """``(long, short)`` of ``symbol``: the hedge book's legs under ``oms="hedging"``, else
        the net position split by sign."""
        if self._hedge is not None:
            return self._hedge.legs(symbol)
        held = self._portfolio.position(symbol).quantity
        return max(held, _ZERO), max(-held, _ZERO)

    def _hedge_legs(self) -> tuple[tuple[str, Decimal, Decimal], ...]:
        hedge = self._hedge
        if hedge is None:
            return ()
        return tuple((s, *hedge.legs(s)) for s in hedge.symbols())

    def _margin_items(self, acct: BarAccount) -> list[MarginItem]:
        """Positions as the margin check sees them: the net positions, or each leg of the hedge
        book separately (so a hedged pair carries the margin of both legs)."""
        hedge = self._hedge
        if hedge is None:
            return acct.margin_items()
        policy = acct.margin
        assert policy is not None
        items: list[MarginItem] = []
        for symbol in hedge.symbols():
            mark = self._portfolio.mark_of(symbol)
            assert mark is not None
            rules = self._rules_of(symbol)
            instrument = self._instruments[symbol]
            _, maintenance = policy.rates(None if rules is None else rules.margin)
            long, short = hedge.legs(symbol)
            gain_long, gain_short = hedge.unrealized(symbol, mark, instrument.multiplier)
            for size, gain in ((long, gain_long), (-short, gain_short)):
                if size:
                    items.append(
                        MarginItem(
                            symbol,
                            size,
                            mark,
                            instrument.multiplier,
                            gain,
                            maintenance,
                            acct.lot_of(symbol),
                        )
                    )
        return items

    def _overlap_value(self) -> Decimal:
        """Notional held on both sides, which the net exposure hides (added to the gross)."""
        hedge = self._hedge
        assert hedge is not None
        total = _ZERO
        for symbol in hedge.symbols():
            mark = self._portfolio.mark_of(symbol)
            if mark is not None:
                total += hedge.overlap(symbol) * mark * self._instruments[symbol].multiplier
        return total

    def _execute(
        self,
        order: Order,
        quantity: Decimal,
        bar: Bar,
        instrument: Instrument,
        used: Decimal,
        clock: SymbolClock | None,
        *,
        reference: Decimal | None = None,
        fixed: tuple[Decimal, Liquidity] | None = None,
    ) -> Fill | None:
        """Quote a plain order on the main board, or on its own board (PLO, negotiated, odd lot)."""
        boards = self._boards
        rules = None if clock is None else clock.rules
        instrument = self._priced(instrument, clock)
        if order.type in SPECIAL_TYPES or (
            boards.active and reference is None and fixed is None and boards.is_odd(order, rules)
        ):
            assert clock is not None
            return boards.fill(order, quantity, bar, instrument, clock, used)
        return self._exchange.execute(
            order, quantity, bar, instrument, used, reference=reference, fixed=fixed
        )

    def _basket_issue(self, kind: OrderType, spec: OrderSpec) -> str:
        if kind not in _PLAIN_TYPES or not spec.is_plain_leg:
            return "basket legs must be plain market, limit, at_open or at_close orders"
        return ""

    def _join_basket(self, order_id: int, link: BasketLink) -> None:
        members = self._baskets.setdefault(link.group_id, [])
        if len(members) >= link.size:
            raise ValueError(f"basket {link.group_id} already has its {link.size} legs")
        members.append(order_id)
        self._basket_links[link.group_id] = link

    def _kill_basket(self, legs: list[_Ticket], reason: str) -> None:
        for ticket in legs:
            if ticket.order.id in self._pending:
                self._finish(ticket, OrderStatus.CANCELLED, reason)

    def _run_basket(
        self, link: BasketLink, step: Mapping[str, Bar], volume_used: dict[str, Decimal], ts: int
    ) -> None:
        """All-or-none basket on one bar: every leg fills in full or none does.  The legs are first
        quoted against a trial ledger (earlier legs applied, volume tallies shared); only when each
        can fill in full are the real fills made, so the real run repeats the trial.  A leg the
        venue rejects (or a risk rule refuses) ends the whole basket."""
        group = link.group_id
        members = [self._tickets[i] for i in self._baskets[group]]
        live = [t for t in members if t.order.id in self._pending]
        dead = next(
            (t for t in members if t.status.is_terminal and t.remaining == t.order.quantity), None
        )
        if dead is not None:
            self._kill_basket(live, f"basket {group}: leg {dead.order.id} {dead.status.value}")
            return
        if len(members) < link.size or any(
            t.ready_ts >= ts or t.held or t.order.symbol not in step for t in live
        ):
            return
        live.sort(key=lambda t: (self._adds_risk(t), t.prio))
        trial = self._portfolio.copy()
        hedge = None if self._hedge is None else self._hedge.copy()
        tally = dict(volume_used)
        acct = self._acct
        for ticket in live:
            order = ticket.order
            clock = self._clocks.get(order.symbol)
            ruled = clock if clock is not None and clock.rules is not None else None
            ended = f"basket {group}: leg {order.id} rejected"
            if ruled is not None and not self._venue_open(ticket, ruled):
                if order.id not in self._pending:  # the one-time venue check refused the leg
                    self._kill_basket(live, ended)
                return
            if acct is not None and order.symbol in acct.expired:
                self._finish(
                    ticket,
                    OrderStatus.REJECTED,
                    f"{order.symbol} contract expired on {acct.expired[order.symbol]}",
                )
                self._kill_basket(live, ended)
                return
            if (
                ruled is not None
                and order.type is not OrderType.NEGOTIATED
                and (ruled.locked_up if order.side is Side.BUY else ruled.locked_down)
            ):
                return
            instrument = self._instruments[order.symbol]
            key = self._boards.volume_key(order, None if ruled is None else ruled.rules)
            used = tally.get(key, _ZERO)
            fill = self._execute(
                order, ticket.remaining, step[order.symbol], instrument, used, ruled
            )
            if fill is None or fill.quantity < ticket.remaining:
                return
            why = self._violation(fill, trial, hedge)
            if why:
                self._finish(ticket, OrderStatus.REJECTED, why)
                self._kill_basket(live, ended)
                return
            trial.apply(fill)
            if hedge is not None:
                hedge.apply(
                    order.symbol,
                    fill.side,
                    fill.quantity,
                    fill.price,
                    instrument.multiplier,
                    reduce_only=order.reduce_only,
                )
            tally[key] = used + fill.quantity
        for ticket in live:
            self._attempt(ticket, step[ticket.order.symbol], volume_used)

    def _basket_reports(self) -> tuple[BasketReport, ...]:
        if not self._baskets:
            return ()
        by_order: dict[int, list[Fill]] = {}
        for fill in self._fills:
            by_order.setdefault(fill.order_id, []).append(fill)
        out = []
        for group, ids in self._baskets.items():
            legs = []
            for order_id in ids:
                ticket = self._tickets[order_id]
                symbol = ticket.order.symbol
                legs.append(
                    BasketLeg(
                        order_id,
                        symbol,
                        ticket.status.value,
                        tuple(
                            (f.signed_quantity, f.price, f.fee) for f in by_order.get(order_id, ())
                        ),
                        self._instruments[symbol].multiplier,
                        self._portfolio.mark_of(symbol),
                    )
                )
            out.append(basket_report(group, self._basket_links[group].all_or_none, legs))
        return tuple(out)

    def _fold_trailing(self) -> None:
        """Fold each completed bar into the trailing stops of its symbol (after the bar's checks:
        a stop only ever uses bars that were already complete when it was checked)."""
        for order_id in list(self._trailing):
            ticket = self._trailing[order_id]
            bo = ticket.bo
            if order_id not in self._pending or bo is None or bo.triggered:
                del self._trailing[order_id]
                continue
            bar = self._bars.get(ticket.order.symbol)
            if bar is None or ticket.held or self._ts < ticket.trail_since:
                continue
            instrument = self._instruments[ticket.order.symbol]
            clock = self._clocks.get(ticket.order.symbol)
            ord_.update_trail(bo.order, bo.cond, bar, self._priced(instrument, clock))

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
        ruled = clock if clock is not None and clock.rules is not None else None
        if ruled is not None and not self._venue_open(ticket, ruled):
            return
        acct = self._acct
        if acct is not None:
            if order.symbol in acct.expired:
                self._finish(
                    ticket,
                    OrderStatus.REJECTED,
                    f"{order.symbol} contract expired on {acct.expired[order.symbol]}",
                )
                return
            if acct.rooms and order.side is Side.BUY and not ticket.room:
                ticket.room = True
                reason = acct.reserve_room(order.id, order.symbol, ticket.remaining)
                if reason:
                    self._finish(ticket, OrderStatus.REJECTED, reason)
                    return
        locked = (  # a put-through trade does not need the board's liquidity
            ruled is not None
            and order.type is not OrderType.NEGOTIATED
            and (ruled.locked_up if order.side is Side.BUY else ruled.locked_down)
        )
        instrument = self._instruments[order.symbol]
        key = self._boards.volume_key(order, None if ruled is None else ruled.rules)
        used = volume_used.get(key, _ZERO)
        bo = ticket.bo
        if bo is None:
            if locked:
                return
            fill = self._execute(order, ticket.remaining, bar, instrument, used, ruled)
        else:
            fill = self._plan_fill(ticket, bo, bar, instrument, used, ruled, locked)
        if fill is None:
            return
        reason = self._violation(fill)
        if reason:
            self._finish(ticket, OrderStatus.REJECTED, reason)
            return
        before = self._portfolio.position(order.symbol).quantity
        self._portfolio.apply(fill)
        if self._hedge is not None:
            self._hedge.apply(
                order.symbol,
                fill.side,
                fill.quantity,
                fill.price,
                instrument.multiplier,
                reduce_only=order.reduce_only,
            )
        if clock is not None and fill.side is Side.BUY:
            covered = min(fill.quantity, -before) if before < 0 else _ZERO
            clock.record_buy(fill.quantity - covered)
        self._fills.append(fill)
        if self._acct is not None:
            self._after_fill(fill, before, order.tag)
        volume_used[key] = used + fill.quantity
        ticket.remaining -= fill.quantity
        ticket.notional += fill.quantity * fill.price
        if bo is not None:
            self._notes(ticket, ord_.after_fill(bo, fill.price, ticket.remaining))
        full = ticket.remaining == 0
        actions = None
        if self._linked:
            actions = self._contingency.on_fill(
                order.id, fill.quantity, order.quantity - ticket.remaining, full
            )
        if full:
            self._finish(ticket, OrderStatus.FILLED, "")
        else:
            self._log(ticket, OrderStatus.PARTIALLY_FILLED, f"{fill.quantity} at {fill.price}")
        if actions:
            self._apply(actions, fill.price)
        self.time_state.on_fill(self._ctx, fill)
        self._strategy.on_fill(self._ctx, fill)

    def _plan_fill(
        self,
        ticket: _Ticket,
        bo: BarOrder,
        bar: Bar,
        instrument: Instrument,
        used: Decimal,
        clock: SymbolClock | None,
        locked: bool,
    ) -> Fill | None:
        """Run the conditional / extended order logic for this bar; the fill it asks for."""
        order = ticket.order
        held = self._portfolio.position(order.symbol).quantity
        if self._hedge is not None:  # a reduce-only order sees the leg it would close
            reducible = self._hedge.reducible(order.symbol, order.side)
            held = reducible if order.side is Side.SELL else -reducible
        sellable = None
        if clock is not None and held > 0 and order.side is Side.SELL and clock.has_locks:
            sellable = clock.sellable(held)
        rules = None if clock is None else clock.rules
        plan = ord_.plan_bar(
            bo,
            bar,
            self._priced(instrument, clock),
            ticket.remaining,
            self._policy,
            position=held,
            sellable=sellable,
            locked=locked,
            release_mtl=rules is not None and rules.supports_order_type("MTL"),
        )
        self._notes(ticket, plan.notes)
        if plan.action == "cancel":
            self._finish(ticket, plan.terminal, plan.reason)
            return None
        if plan.action == "skip":
            return None
        assert plan.order is not None
        if rules is not None and any(s is OrderStatus.TRIGGERED for s, _ in plan.notes):
            released = plan.order
            if released.limit_price is not None and clock is not None:  # re-check what was sent
                why = rules.check_order(
                    released.side,
                    ticket.remaining,
                    released.limit_price,
                    clock.reference,
                    wide=clock.wide,
                )
                if why:
                    self._finish(ticket, OrderStatus.REJECTED, f"released order: {why}")
                    return None
        return self._execute(
            plan.order,
            plan.quantity,
            bar,
            instrument,
            used,
            clock,
            reference=plan.reference,
            fixed=plan.fixed,
        )

    def _venue_open(self, ticket: _Ticket, clock: SymbolClock) -> bool:
        """Whether the venue is open for the order in the current bar; the first time it is, the
        order (limit and trigger prices included) is checked and may be rejected."""
        order = ticket.order
        rules = clock.rules
        assert rules is not None
        if not clock.accepts(order.type):
            return False
        if not ticket.checked:
            ticket.checked = True
            if order.type is OrderType.NEGOTIATED:
                assert order.limit_price is not None
                reason = self._boards.negotiated_issue(
                    order.quantity, order.limit_price, rules, clock
                )
            else:
                reason = rules.check_order(
                    order.side, order.quantity, order.limit_price, clock.reference, wide=clock.wide
                )
            if not reason and order.trigger_price is not None:
                why = rules.check_order(
                    order.side,
                    order.quantity,
                    order.trigger_price,
                    clock.reference,
                    wide=clock.wide,
                )
                reason = f"trigger {why}" if why else None
            if reason:
                self._finish(ticket, OrderStatus.REJECTED, reason)
                return False
        return True

    def _leverage_cap(self) -> Decimal:
        """Largest ``notional / equity`` the risk rules allow (``max_leverage`` over the initial
        margin fraction when a margin model is on)."""
        acct = self._acct
        if acct is not None and acct.margin is not None:
            return self._config.max_leverage / acct.margin.initial
        return self._config.max_leverage

    def _violation(
        self, fill: Fill, portfolio: Portfolio | None = None, hedge: HedgeBook | None = None
    ) -> str:
        """Reason the fill breaks a risk rule, or an empty string.  A basket's dry run passes a
        trial ``portfolio`` / ``hedge`` book with its earlier legs applied."""
        portfolio = self._portfolio if portfolio is None else portfolio
        hedge = self._hedge if hedge is None else hedge
        symbol = fill.symbol
        clock = self._clocks.get(symbol)
        rules = clock.rules if clock is not None else None
        sell = fill.side is Side.SELL
        if hedge is None:
            before = portfolio.position(symbol).quantity
            after = before + fill.signed_quantity
            grows = abs(after) > abs(before)
            opens_short, short_size, held_long, leg_after = after < 0, -after, before, after
            sells_long = sell
        else:  # hedging: a reduce-only fill closes a leg, anything else opens or adds to one
            reduce = self._tickets[fill.order_id].order.reduce_only
            long, short = hedge.legs(symbol)
            grows = not reduce
            opens_short = sell and not reduce
            short_size = short + fill.quantity if opens_short else short
            held_long = long
            leg_after = -short_size if opens_short else long + fill.quantity
            sells_long = sell and reduce
        if opens_short and rules is not None and not rules.allow_short:
            return f"short selling not allowed on {rules.id}"
        if opens_short and not self._config.allow_short:
            return "short selling disabled"
        acct = self._acct
        if acct is not None:
            fin = acct.financing
            if opens_short and sell and fin is not None:
                available = fin.shortable(symbol, self._today)
                if available is not None and short_size > available:
                    return (
                        f"no borrow available for {symbol}: short {short_size} exceeds the "
                        f"{available} shares located"
                    )
            if acct.futures is not None and symbol in acct.futures_symbols and grows:
                why = acct.futures.position_issue(leg_after)
                if why:
                    return f"position limit: {why}"
        if sells_long and held_long > 0 and clock is not None and clock.has_locks:
            sold = min(fill.quantity, held_long)
            sellable = clock.sellable(held_long)
            if sold > sellable:
                return clock.lock_reason(sold, sellable)
        if not grows:
            return ""
        trial = portfolio.copy()
        trial.apply(fill)
        trial_hedge = None
        if hedge is not None:
            trial_hedge = hedge.copy()
            multiplier = self._instruments[symbol].multiplier
            trial_hedge.apply(symbol, fill.side, fill.quantity, fill.price, multiplier)
        if (
            trial.equity <= 0
            or self._requirement(trial, trial_hedge) > self._config.max_leverage * trial.equity
        ):
            return "leverage limit exceeded"
        if acct is not None and acct.settlement is not None and fill.side is Side.BUY:
            return acct.settlement_issue(fill, rules, self._today, self._leverage_cap())
        return ""

    def _requirement(self, portfolio: Portfolio, hedge: HedgeBook | None = None) -> Decimal:
        """Collateral the book needs: full notional, ``margin`` x notional for margined rules, or
        the margin model's initial fraction of notional.  Under hedging the notional is the gross
        of both legs."""
        total = _ZERO
        acct = self._acct
        modelled = acct is not None and acct.margin is not None
        if hedge is None:
            rows = [(p.symbol, abs(portfolio.market_value(p.symbol))) for p in portfolio.positions]
        else:
            rows = []
            for symbol in hedge.symbols():
                mark = portfolio.mark_of(symbol)
                if mark is not None:
                    value = hedge.gross(symbol) * mark * self._instruments[symbol].multiplier
                    rows.append((symbol, value))
        for symbol, value in rows:
            if modelled:
                assert acct is not None
                total += acct.initial_rate(symbol) * value
                continue
            clock = self._clocks.get(symbol)
            margin = None if clock is None or clock.rules is None else clock.rules.margin
            total += value if margin is None else margin * value
        return total

    def _synthetic_close(
        self, symbol: str, held: Decimal, price: Decimal, tag: str, reason: str
    ) -> SyntheticFill:
        """Close ``held`` at ``price`` by a venue-imposed fill (no fee), recorded as a fill and as
        a filled order carrying ``tag``; the strategy is notified."""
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
            tag,
        )
        self._next_id += 1
        fill = SyntheticFill(order.id, symbol, side, abs(held), price, self._ts)
        self._portfolio.apply(fill)
        self._fills.append(fill)
        self._tickets[order.id] = _Ticket(
            order, _ZERO, abs(held) * price, OrderStatus.FILLED, reason
        )
        self.time_state.on_fill(self._ctx, fill)
        self._strategy.on_fill(self._ctx, fill)
        return fill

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
        if self._hedge is not None:
            self._hedge.flatten(symbol)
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
        self._delist_warnings.append(
            f"{symbol} delisted on {spell.end}: closed {held} at {price} ({basis})"
        )
        self._synthetic_close(symbol, held, price, "delisting", "delisted")
        return True

    # -- account: futures, rights, margin, rolls ---------------------------------------

    def _day_ends(self, index: int) -> bool:
        timeline = self._data.timeline
        if self._daily or index + 1 >= len(timeline):
            return True
        return self._local_date(timeline[index + 1], self._tz_all) != self._today

    def _close_of_day(self, index: int, ts: int) -> None:
        """After the bar's marks: futures variation / expiry, unsettled cash series, cash flows."""
        acct = self._acct
        assert acct is not None
        if acct.futures is not None and self._day_ends(index):
            closes = {s: b.close for s, b in self._bars.items()}
            for symbol, price, basis in acct.futures_eod(ts, self._today, closes):
                self._expire(symbol, price, basis)
        if self._portfolio.settlement is not None:
            acct.unsettled.append(self._portfolio.settlement.unsettled)
        acct.apply_flows(ts, self._today)

    def _expire(self, symbol: str, price: Decimal, basis: str) -> None:
        """Contract expiry: working orders end and the position closes at the final settlement
        price (already booked as the day's variation)."""
        for ticket in list(self._pending.values()):
            if ticket.order.symbol == symbol:
                self._finish(ticket, OrderStatus.CANCELLED, "contract expired")
        if self._hedge is not None:
            self._hedge.flatten(symbol)
        held = self._portfolio.position(symbol).quantity
        if held == 0:
            return
        self._futures_warnings.append(
            f"{symbol} expired on {self._today}: closed {held} at {price} ({basis})"
        )
        self._synthetic_close(symbol, held, price, "expiry", "expired")

    def _roll(self, ts: int) -> None:
        """Send the close / open pair of every roll due after this bar (tag ``roll``); under
        hedging each leg is closed by a reduce-only order and reopened on the next contract."""
        for spec in self._roll_at.get(ts, ()):
            if self._hedge is None:
                held = self._portfolio.position(spec.from_symbol).quantity
                if held == 0:
                    continue
                closing = Side.SELL if held > 0 else Side.BUY
                opening = Side.BUY if held > 0 else Side.SELL
                self.submit(spec.from_symbol, closing, abs(held), None, TimeInForce.GTC, "roll")
                self.submit(spec.to_symbol, opening, abs(held), None, TimeInForce.GTC, "roll")
                continue
            long, short = self._hedge.legs(spec.from_symbol)
            for size, closing, opening in (
                (long, Side.SELL, Side.BUY),
                (short, Side.BUY, Side.SELL),
            ):
                if size == 0:
                    continue
                close = OrderSpec(reduce_only=True)
                self.submit(
                    spec.from_symbol,
                    closing,
                    size,
                    None,
                    TimeInForce.GTC,
                    "roll",
                    OrderType.MARKET,
                    close,
                )
                self.submit(spec.to_symbol, opening, size, None, TimeInForce.GTC, "roll")

    def _register_rights(self, action: CorporateAction, quantity: Decimal) -> None:
        """Entitle a long holder at the ex-date: ``floor(quantity * value)`` new shares at the
        subscription price (shorts and fractions get nothing)."""
        if quantity <= 0:
            return
        shares = (quantity * action.value).to_integral_value(rounding=ROUND_DOWN)
        policy = action.policy or self._config.rights_policy
        if shares <= 0 or policy == "lapse":
            return
        assert action.price is not None
        self._portfolio.add_right(action.symbol, shares, action.price)
        self._rights_due.append((action, shares, policy))

    def _pay_rights(self) -> None:
        keep = []
        for entry in self._rights_due:
            action, shares, policy = entry
            if self._today < action.pays_on:
                keep.append(entry)
                continue
            self._settle_right(action, shares, policy)
        self._rights_due = keep

    def _settle_right(self, action: CorporateAction, shares: Decimal, policy: str) -> None:
        """Payment date: subscribe (pay the price, new shares locked until listing) or sell the
        rights at their theoretical value ``shares * max(mark - price, 0)``."""
        portfolio = self._portfolio
        symbol = action.symbol
        price = action.price
        assert price is not None
        multiplier = self._instruments[symbol].multiplier
        portfolio.drop_right(symbol, shares, price)
        if policy == "sell":
            mark = portfolio.mark_of(symbol)
            if mark is not None and mark > price:
                portfolio.credit_rights_sale(shares * (mark - price) * multiplier)
            return
        acct = self._acct
        borrowing = self._config.max_leverage > 1 or (acct is not None and acct.margin is not None)
        affordable = shares
        if not borrowing:
            unit = price * multiplier
            affordable = min(
                shares, (max(portfolio.cash, _ZERO) / unit).to_integral_value(rounding=ROUND_DOWN)
            )
        if affordable < shares:
            self._rights_warnings.append(
                f"{symbol} rights {action.ex_date}: cash covers {affordable} of {shares} new "
                "shares; the rest lapsed"
            )
        if affordable <= 0:
            return
        portfolio.reinvest(symbol, affordable, price)
        clock = self._clocks.get(symbol)
        if clock is not None and clock.date is not None and action.listing_date is not None:
            clock.lock_until_listed(action.listing_date, affordable)

    def _forced_pending(self) -> dict[tuple[str, Side], Decimal]:
        """Quantity per ``(symbol, closing side)`` that working ``margin_call`` orders are still
        closing."""
        out: dict[tuple[str, Side], Decimal] = {}
        for ticket in self._pending.values():
            if ticket.order.tag == "margin_call":
                key = (ticket.order.symbol, ticket.order.side)
                out[key] = out.get(key, _ZERO) + ticket.remaining
        return out

    def _margin_step(self, ts: int, equity: Decimal) -> None:
        """Margin check at the bar's marks: warning hook, call hook and forced liquidation orders
        (market orders tagged ``margin_call``, so every venue rule still applies)."""
        acct = self._acct
        assert acct is not None and acct.margin is not None
        items = self._margin_items(acct)
        status = acct.assess(equity, items)
        requirement = status.maintenance_requirement
        if status.state == "ok":
            self._margin_state = "ok"
            return
        ratio = status.ratio
        shown = "n/a" if ratio is None else f"{ratio:.4f}"
        if status.state == "warning":
            if self._margin_state != "warning":
                acct.margin_events.append(
                    MarginEvent(ts, "warning", equity, requirement, f"equity/requirement {shown}")
                )
            self._margin_state = "warning"
            hook = getattr(self._strategy, "on_margin_warning", None)
            if hook is not None:
                hook(self._ctx)
            return
        if self._margin_state != "call":
            acct.margin_events.append(
                MarginEvent(ts, "call", equity, requirement, f"equity/requirement {shown}")
            )
        self._margin_state = "call"
        pending = self._forced_pending()
        virtual: list[MarginItem] = []
        for item in items:
            closing = Side.SELL if item.quantity > 0 else Side.BUY
            left = abs(item.quantity) - pending.get((item.symbol, closing), _ZERO)
            if left > 0:
                virtual.append(replace(item, quantity=left if item.quantity > 0 else -left))
        requests: list[MarginRequest] = plan_liquidation(acct.margin, equity, virtual)
        hook = getattr(self._strategy, "on_margin_call", None)
        if hook is not None:
            answer = hook(self._ctx, list(requests))
            if answer is not None:
                requests = list(answer)
        if not requests:
            if not pending:
                acct.margin_events.append(
                    MarginEvent(ts, "unmet", equity, requirement, "no liquidation order sent")
                )
            return
        sent = []
        for request in requests:
            order_id = self.submit(
                request.symbol,
                request.side,
                request.quantity,
                None,
                TimeInForce.GTC,
                "margin_call",
                OrderType.MARKET,
                OrderSpec(reduce_only=True) if self._hedge is not None else None,
            )
            self._fprio -= 1
            self._tickets[order_id].prio = self._fprio
            sent.append(f"{request.side.value} {request.quantity} {request.symbol}")
        acct.margin_events.append(
            MarginEvent(ts, "liquidation", equity, requirement, "; ".join(sent))
        )

    def _after_fill(self, fill: Fill, before: Decimal, tag: str) -> None:
        """Account effects of an executed fill: settlement ledger, FOL room, liquidation fee."""
        acct = self._acct
        assert acct is not None
        rules = self._rules_of(fill.symbol)
        acct.after_fill(fill, before, rules, self._today, self._ts)
        if acct.rooms:
            if fill.side is Side.BUY:
                acct.room_filled(fill.order_id, fill.symbol, fill.quantity)
            else:
                acct.room_sold(fill, before, rules, self._today)
        policy = acct.margin
        if tag == "margin_call" and policy is not None and policy.liquidation_fee_rate > 0:
            multiplier = self._instruments[fill.symbol].multiplier
            fee = fill.quantity * fill.price * multiplier * policy.liquidation_fee_rate
            self._portfolio.charge(-fee)
            acct.entry(self._ts, "liquidation_fee", -fee, fill.symbol)

    @staticmethod
    def _lapse(ticket: _Ticket) -> tuple[OrderStatus, str]:
        if ticket.order.tif is TimeInForce.DAY:
            return OrderStatus.EXPIRED, "day order expired"
        return OrderStatus.CANCELLED, f"{ticket.order.tif.value} remainder cancelled"

    def _finish(
        self, ticket: _Ticket, status: OrderStatus, reason: str, at: int | None = None
    ) -> None:
        order_id = ticket.order.id
        ticket.status = status
        ticket.reason = reason
        del self._pending[order_id]
        self._log(ticket, status, reason, at=at)
        if self._gtd:
            self._gtd.discard(order_id)
        if self._acct is not None and self._acct.rooms:
            self._acct.room_release(order_id, ticket.order.symbol)
        if self._linked:
            filled = ticket.order.quantity - ticket.remaining
            self._apply(self._contingency.on_terminal(order_id, status.value, filled))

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
        warnings.extend(self._rights_warnings)
        warnings.extend(self._futures_warnings)
        warnings.extend(self._exchange.guard.notes())
        acct = self._acct
        if acct is not None:
            warnings.extend(acct.warnings)
            calls = sum(1 for e in acct.margin_events if e.kind == "call")
            forced = sum(1 for t in self._tickets.values() if t.order.tag == "margin_call")
            if calls:
                warnings.append(f"{calls} margin call(s); {forced} forced order(s) sent")
            unmet = sum(1 for e in acct.margin_events if e.kind == "unmet")
            if unmet:
                warnings.append(f"{unmet} margin call(s) produced no liquidation order")
        if self._pending:
            warnings.append(f"{len(self._pending)} order(s) unfilled at end of data")
        blocked = sum(1 for t in self._tickets.values() if t.bo is not None and t.bo.settle_blocked)
        if blocked:
            warnings.append(
                f"{blocked} exit/conditional order(s) waited for settlement before they could sell"
            )
        if self._ruined_at is not None:
            warnings.append(
                f"equity exhausted at ts_ns={self._ruined_at}; simulation halted at that bar"
            )
        return tuple(warnings)


_RUN = diag.probe(__name__, "run")
_ON_BAR = diag.probe(__name__, "strategy.on_bar")


def _timed_on_bar(on_bar: Any) -> Any:
    """``on_bar`` timed per call; used only while diagnostics are on, so the loop stays bare."""

    def timed(ctx: Context) -> None:
        with _ON_BAR:
            on_bar(ctx)

    return timed


_FREEZE_LOCK = threading.Lock()
_FREEZE_DEPTH = 0
_FREEZE_OWNED = False  # this module froze the heap, so it must thaw it


def _freeze_heap() -> None:
    """Move the objects that exist now (the bar data, mostly) out of the collector's sight for the
    duration of a run: otherwise each full collection during the run re-scans every ``Bar``.

    Only the first of several concurrent runs freezes, and only when nothing is frozen yet (a heap
    someone else froze is left alone, now and afterwards).  ``VIETQUANT_GC_FREEZE=0`` turns it
    off.  Nothing is disabled or lost; the heap is thawed when the last concurrent run ends."""
    global _FREEZE_DEPTH, _FREEZE_OWNED
    with _FREEZE_LOCK:
        if _FREEZE_DEPTH == 0:
            _FREEZE_OWNED = False
            if os.environ.get("VIETQUANT_GC_FREEZE") != "0" and gc.get_freeze_count() == 0:
                gc.freeze()
                _FREEZE_OWNED = True
        _FREEZE_DEPTH += 1


def _thaw_heap() -> None:
    global _FREEZE_DEPTH, _FREEZE_OWNED
    with _FREEZE_LOCK:
        _FREEZE_DEPTH -= 1
        if _FREEZE_DEPTH == 0 and _FREEZE_OWNED:
            gc.unfreeze()
            _FREEZE_OWNED = False


def run_backtest(
    data: MarketData,
    instruments: Mapping[str, Instrument],
    strategy: Strategy,
    config: BacktestConfig,
) -> BacktestResult:
    """Run ``strategy`` over ``data``; the strategy object is reset through ``on_start``.

    While a run is in progress the objects that already exist (the bars) are frozen out of the
    cyclic garbage collector with ``gc.freeze`` unless something is already frozen; set the
    environment variable ``VIETQUANT_GC_FREEZE=0`` to leave the collector untouched."""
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
    if config.statuses is not None:
        unknown = sorted(set(config.statuses.symbols) - set(data.symbols))
        if unknown:
            raise ValueError(f"statuses for symbols not in the data: {', '.join(unknown)}")
    if config.foreign is not None:
        unknown = sorted(set(config.foreign.rooms) - set(data.symbols))
        if unknown:
            raise ValueError(f"foreign room for symbols not in the data: {', '.join(unknown)}")
    unknown = sorted(set(config.initial_positions) - set(data.symbols))
    if unknown:
        raise ValueError(f"initial positions for symbols not in the data: {', '.join(unknown)}")
    if config.financing is not None:
        named = set(config.financing.borrow) | set(config.financing.locate)
        named |= set(config.financing.funding)
        unknown = sorted(named - set(data.symbols))
        if unknown:
            raise ValueError(f"financing names symbols not in the data: {', '.join(unknown)}")
    if config.futures is not None:
        named = set(config.futures.settle_prices) | set(config.futures.final_prices)
        named |= set(config.futures.expiries) | (config.futures.symbols or set())
        unknown = sorted(named - set(data.symbols))
        if unknown:
            raise ValueError(f"futures config names symbols not in the data: {', '.join(unknown)}")
    held = {s: instruments[s] for s in data.symbols}
    sim = _Simulation(data, held, strategy, config)
    _freeze_heap()
    try:
        with _RUN:
            return sim.run()
    finally:
        sim.release()
        _thaw_heap()
