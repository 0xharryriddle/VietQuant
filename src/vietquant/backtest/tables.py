"""Backtest results as :class:`~vietquant.tables.Table` objects for pandas, polars, SQL or R."""

from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal

from vietquant.analytics import round_trips
from vietquant.backtest.engine import BacktestResult, OrderRecord
from vietquant.core.domain import Instrument, from_ns
from vietquant.tables import Table

_ONE = Decimal(1)


def _value(item: object) -> object:
    return getattr(item, "value", item)


def _trail(record: OrderRecord, field: str) -> object:
    trail = record.order.trail
    if trail is None:
        return None
    return _value(getattr(trail, field))


def _contingency(record: OrderRecord, field: str) -> object:
    link = record.order.contingency
    return None if link is None else _value(getattr(link, field))


def _history(record: OrderRecord) -> str:
    """``ts:status:reason`` transitions joined by ``|`` (UTC ISO times)."""
    return " | ".join(
        f"{from_ns(h.ts_ns).isoformat()} {h.status.value}" + (f": {h.reason}" if h.reason else "")
        for h in record.history
    )


def result_tables(
    result: BacktestResult, instruments: Mapping[str, Instrument]
) -> dict[str, Table]:
    """Split a result into analysis-ready tables; timestamps are UTC bar-close times.

    - ``equity``: ``ts, equity, cash, benchmark, gross_exposure, net_exposure, returns,
      drawdown``.  ``returns`` is the bar-to-bar equity return (``None`` on the first bar);
      ``drawdown`` is equity over its running peak minus 1 (<= 0); ``benchmark`` is ``None``
      when the run had no benchmark.
    - ``weights``: long format ``ts, symbol, weight`` (portfolio weights after each bar).
    - ``orders``: every order with its final status, fill quantity and average price, plus the
      conditional-order columns ``trigger_price``, ``trail_kind/offset/activation``, ``level``
      (last trailing level), ``post_only``, ``reduce_only``, ``expire``, the contingency link
      (``contingency``, ``group_id``, ``parent_id``), ``emulated`` and ``history`` (every state
      transition with its reason).
    - ``fills``: executions with ``fee`` and ``notional`` (price x quantity x multiplier).
    - ``trades``: FIFO round trips (``vietquant.analytics.round_trips``) with entry/exit
      times, prices, ``fees``, ``pnl``, ``return`` and ``holding_seconds``.
    - ``positions``: final open positions.

    Money columns are ``float`` (tables are for analysis; the result keeps exact decimals).
    """

    def multiplier(symbol: str) -> Decimal:
        instrument = instruments.get(symbol)
        return instrument.multiplier if instrument is not None else _ONE

    stamps = [from_ns(t) for t in result.timestamps]
    equity = result.equity
    peak = Decimal(0)
    returns: list[float | None] = []
    drawdown: list[float] = []
    for i, value in enumerate(equity):
        peak = max(peak, value)
        drawdown.append(float(value / peak - 1) if peak > 0 else 0.0)
        previous = equity[i - 1] if i else None
        returns.append(float(value / previous - 1) if previous else None)
    tables = {
        "equity": Table(
            {
                "ts": stamps,
                "equity": equity,
                "cash": result.cash,
                "benchmark": result.benchmark_equity or [None] * len(stamps),
                "gross_exposure": result.gross_exposure,
                "net_exposure": result.net_exposure,
                "returns": returns,
                "drawdown": drawdown,
            },
            name="equity",
        )
    }
    weight_rows = [
        (stamp, symbol, weight)
        for stamp, weights in zip(stamps, result.weights, strict=True)
        for symbol, weight in weights.items()
    ]
    tables["weights"] = Table(
        {
            "ts": [r[0] for r in weight_rows],
            "symbol": [r[1] for r in weight_rows],
            "weight": [r[2] for r in weight_rows],
        },
        name="weights",
    )
    tables["orders"] = Table(
        {
            "order_id": [r.order.id for r in result.orders],
            "ts": [from_ns(r.order.ts_ns) for r in result.orders],
            "symbol": [r.order.symbol for r in result.orders],
            "side": [_value(r.order.side) for r in result.orders],
            "type": [_value(r.order.type) for r in result.orders],
            "quantity": [r.order.quantity for r in result.orders],
            "limit_price": [r.order.limit_price for r in result.orders],
            "tif": [_value(r.order.tif) for r in result.orders],
            "tag": [r.order.tag for r in result.orders],
            "status": [_value(r.status) for r in result.orders],
            "filled_quantity": [r.filled_quantity for r in result.orders],
            "avg_price": [r.avg_price for r in result.orders],
            "reason": [r.reason for r in result.orders],
            "trigger_price": [r.order.trigger_price for r in result.orders],
            "trail_kind": [_trail(r, "kind") for r in result.orders],
            "trail_offset": [_trail(r, "offset") for r in result.orders],
            "trail_activation": [_trail(r, "activation") for r in result.orders],
            "level": [r.level for r in result.orders],
            "post_only": [r.order.post_only for r in result.orders],
            "reduce_only": [r.order.reduce_only for r in result.orders],
            "expire": [
                None if r.order.expire_ts_ns is None else from_ns(r.order.expire_ts_ns)
                for r in result.orders
            ],
            "group_id": [_contingency(r, "group_id") for r in result.orders],
            "parent_id": [_contingency(r, "parent_id") for r in result.orders],
            "contingency": [_contingency(r, "kind") for r in result.orders],
            "emulated": [r.emulated for r in result.orders],
            "history": [_history(r) for r in result.orders],
        },
        name="orders",
    )
    fills = result.fills
    tables["fills"] = Table(
        {
            "order_id": [f.order_id for f in fills],
            "ts": [from_ns(f.ts_ns) for f in fills],
            "symbol": [f.symbol for f in fills],
            "side": [_value(f.side) for f in fills],
            "quantity": [f.quantity for f in fills],
            "price": [f.price for f in fills],
            "fee": [f.fee for f in fills],
            "liquidity": [_value(f.liquidity) for f in fills],
            "notional": [f.quantity * f.price * multiplier(f.symbol) for f in fills],
        },
        name="fills",
    )
    trips = round_trips(
        [
            {
                "ts_ns": f.ts_ns,
                "symbol": f.symbol,
                "side": f.side,
                "quantity": f.quantity,
                "price": f.price,
                "fee": f.fee,
                "multiplier": multiplier(f.symbol),
            }
            for f in fills
        ]
    )
    tables["trades"] = Table(
        {
            "symbol": [t["symbol"] for t in trips],
            "direction": [t["direction"] for t in trips],
            "quantity": [t["quantity"] for t in trips],
            "entry_ts": [from_ns(int(t["entry_ts_ns"])) for t in trips],  # type: ignore[call-overload]
            "exit_ts": [from_ns(int(t["exit_ts_ns"])) for t in trips],  # type: ignore[call-overload]
            "entry_price": [t["entry_price"] for t in trips],
            "exit_price": [t["exit_price"] for t in trips],
            "fees": [t["fees"] for t in trips],
            "pnl": [t["pnl"] for t in trips],
            "return": [t["return"] for t in trips],
            "holding_seconds": [
                (int(t["exit_ts_ns"]) - int(t["entry_ts_ns"])) / 1e9  # type: ignore[call-overload]
                for t in trips
            ],
        },
        name="trades",
    )
    positions = [p for p in result.final_positions if p.quantity != 0]
    tables["positions"] = Table(
        {
            "symbol": [p.symbol for p in positions],
            "quantity": [p.quantity for p in positions],
            "avg_price": [p.avg_price for p in positions],
            "realized_pnl": [p.realized_pnl for p in positions],
        },
        name="positions",
    )
    return tables
