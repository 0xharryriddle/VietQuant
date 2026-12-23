"""Result records of the bar backtest engine and their JSON-safe form."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from vietquant.backtest.boards import (
    BasketReport,
)
from vietquant.backtest.financing import LedgerEntry
from vietquant.backtest.margin import (
    MarginEvent,
)
from vietquant.backtest.orders import (
    PLAIN_TYPES,
)
from vietquant.backtest.portfolio import Position
from vietquant.core.domain import (
    Fill,
    Instrument,
    Order,
    OrderStatus,
    OrderUpdate,
    Trail,
)

_ZERO = Decimal(0)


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


@dataclass(frozen=True, slots=True)
class PositionEvent:
    """A change the engine made to a position without a fill, at the bar ``ts_ns``.

    ``before`` shares of ``symbol`` (signed, negative for a short) became ``after`` shares of
    ``successor``.  ``kind`` says why:

    * ``"split"`` / ``"stock_dividend"``: a split, reverse split, bonus issue or stock dividend
      on its ex-date (``successor`` is ``symbol``; under ``oms="hedging"`` the net of both legs).
    * ``"successor"``: the listing ended with a ticker change or share exchange; ``after``
      counts the shares received for ``before``, a holding of ``successor`` already there is
      added to (or netted against).
    * ``"rights"`` / ``"reinvest"``: ``before`` is 0 and ``after`` shares were bought from cash
      at ``price`` (rights subscribed on their payment date, a cash dividend reinvested).
    * ``"seed"``: ``before`` is 0 and ``after`` (negative for a short) is a position of
      ``BacktestConfig.initial_positions``, held from the first bar at its configured cost
      ``price``; no cash moves (the cost is part of the initial equity).

    ``cash`` is the cash the event credited: the payment for a fraction of a share at ``price``
    (cash in lieu; negative when a short owes it), or minus the cost of the shares bought.
    """

    ts_ns: int
    kind: str
    symbol: str
    successor: str
    before: Decimal
    after: Decimal
    price: Decimal
    cash: Decimal

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form: Decimals as strings."""
        return {
            "ts_ns": self.ts_ns,
            "kind": self.kind,
            "symbol": self.symbol,
            "successor": self.successor,
            "before": str(self.before),
            "after": str(self.after),
            "price": str(self.price),
            "cash": str(self.cash),
        }


@dataclass(frozen=True, slots=True, eq=False)
class BacktestResult:
    """Result of one run.  ``flows`` (net external cash flow booked at each timestamp),
    ``unsettled`` (sale proceeds not yet settled), ``ledger`` (every financing / funding /
    variation / flow cash entry) and ``margin_events`` are empty unless the matching option is
    on.  ``zero_volume_refused`` counts, per symbol, the fill attempts refused on bars with volume
    0 and ``volume_unknown`` lists the symbols whose bars never showed any volume (their
    zero-volume bars were filled); see :class:`~vietquant.backtest.execution.ZeroVolumeGuard`.
    ``position_events`` lists, in time order, every change made to a position without a fill
    (:class:`PositionEvent`): seeded positions, corporate actions, ticker changes, rights
    subscribed, dividends reinvested.  Fills alone do not add up to the positions when it is not
    empty."""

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
    position_events: tuple[PositionEvent, ...] = ()

    def returns(self) -> list[float]:
        """Per-bar returns of the equity curve.  Without external cash flows these are simple
        returns; with them they are time-weighted (:func:`vietquant.analytics.twr_returns`), so a
        deposit or withdrawal is never performance."""
        values = [float(v) for v in self.equity]
        if not any(self.flows):
            return [b / a - 1.0 for a, b in zip(values, values[1:], strict=False)]
        from vietquant.analytics import twr_returns

        return twr_returns(values, [float(f) for f in self.flows])

    def event_rows(self, instruments: Mapping[str, Instrument]) -> list[dict[str, Any]]:
        """``position_events`` as the mappings :func:`vietquant.analytics.round_trips` reads,
        each with the contract ``multiplier`` of its ``successor``."""
        return [
            {**event.to_dict(), "multiplier": instruments[event.successor].multiplier}
            for event in self.position_events
        ]

    def round_trips(self, instruments: Mapping[str, Instrument]) -> list[dict[str, Any]]:
        """The closed round trips of the run: :func:`vietquant.analytics.round_trips` of its
        fills, each with its symbol's contract multiplier (1 without an instrument), across its
        ``position_events``."""
        from vietquant.analytics import round_trips

        one = Decimal(1)
        fills = [
            {
                "ts_ns": f.ts_ns,
                "symbol": f.symbol,
                "side": f.side,
                "quantity": f.quantity,
                "price": f.price,
                "fee": f.fee,
                "multiplier": instruments[f.symbol].multiplier if f.symbol in instruments else one,
            }
            for f in self.fills
        ]
        return round_trips(fills, self.event_rows(instruments))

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
        if self.position_events:
            out["position_events"] = [e.to_dict() for e in self.position_events]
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
        o.type not in PLAIN_TYPES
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
