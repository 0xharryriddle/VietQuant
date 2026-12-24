"""Offline hypothetical fill-tape ledger; no broker or venue integration.

Order events, fills, prices and timestamps are caller-supplied assumptions.
"""

from __future__ import annotations

from collections import deque
from datetime import datetime
from decimal import Context, Decimal, DecimalException, Inexact, localcontext
from heapq import heappop, heappush
from typing import Any

from vietquant.market.profile import (
    MarketProfile,
    SimulationError,
    _decimal,
    _fields,
    _instant,
    _text,
)


def simulate_scenario(scenario: object) -> dict[str, Any]:
    """Run a bounded, single-instrument, long-only synthetic event tape.

    Submit reserves nothing; every supplied fill checks current cash or position.
    Events share a strictly increasing (UTC timestamp, sequence) ordering. An
    optional order expiry is exclusive: expirations are applied before all
    caller events at that instant, and in submit order when expiries coincide.
    The clock advances only on caller events or the optional final mark. Fills
    must be explicitly supplied, positive, and no earlier than their asserted
    market information's effective, availability and ingestion instants. No
    market impact, order book, settlement, tax, slippage or automatic fill is
    modeled. FIFO cost basis excludes fees, which are expensed separately.
    An optional caller-supplied final mark values open inventory; it is not
    assumed executable. Decimal calculations reject precision loss, rather than
    round. This is not tax, settlement or brokerage accounting.
    """
    data = _fields(
        scenario,
        {"initial_cash", "currency", "instrument", "events"},
        optional=frozenset({"profile", "mark"}),
    )
    cash = _decimal(data["initial_cash"], "initial_cash")
    initial_cash = cash
    currency = _text(data["currency"], "currency")
    instrument = _text(data["instrument"], "instrument")
    profile = MarketProfile.from_dict(data["profile"]) if "profile" in data else None
    events = data["events"]
    if not isinstance(events, list) or not events or len(events) > 10_000:
        raise SimulationError("events must contain between 1 and 10000 entries")
    positions = Decimal(0)
    total_fees = Decimal(0)
    gross_realized = Decimal(0)
    open_cost_basis = Decimal(0)
    lots: deque[tuple[Decimal, Decimal]] = deque()
    orders: dict[str, dict[str, Any]] = {}
    expiries: list[tuple[datetime, int, str]] = []
    event_ids: set[str] = set()
    last_key: tuple[datetime, int] | None = None
    trace: list[dict[str, Any]] = []

    def advance_expiries(at: datetime) -> None:
        """Advance the simulated clock without ever consulting wall time."""
        while expiries and expiries[0][0] <= at:
            expires_at, _, order_id = heappop(expiries)
            order = orders[order_id]
            if order["status"] != "open":
                continue
            order["status"] = "expired"
            trace.append(
                {
                    "event_id": None,
                    "type": "expire",
                    "source": "simulator",
                    "at": expires_at.isoformat(),
                    "sequence": None,
                    "order_id": order_id,
                    "order_status": "expired",
                    "remaining": str(order["remaining"]),
                    "cash": str(cash),
                    "position": str(positions),
                    "details": {"reason": "declared_order_expiry"},
                }
            )

    try:
        with localcontext(Context(prec=64, traps=[Inexact])):
            for event in events:
                if not isinstance(event, dict):
                    raise SimulationError("event must be an object")
                kind = event.get("type")
                common = {"id", "type", "at", "sequence", "order_id"}
                if kind == "submit":
                    item = _fields(
                        event, common | {"side", "quantity"}, optional=frozenset({"expires_at"})
                    )
                elif kind == "fill":
                    item = _fields(
                        event,
                        common
                        | {
                            "quantity",
                            "price",
                            "fee",
                            "effective_at",
                            "available_at",
                            "ingested_at",
                        },
                    )
                elif kind == "cancel":
                    item = _fields(event, common)
                else:
                    raise SimulationError("unsupported event type")
                event_id = _text(item["id"], "event id")
                if event_id in event_ids:
                    raise SimulationError("duplicate event id")
                event_ids.add(event_id)
                at = _instant(item["at"], "at")
                if profile is not None and kind in {"submit", "fill"}:
                    status = profile.is_open(at)
                    if status is None:
                        raise SimulationError("event is outside profile coverage")
                    if not status:
                        raise SimulationError("event is outside declared session")
                sequence = item["sequence"]
                if type(sequence) is not int or sequence < 0:
                    raise SimulationError("sequence must be a nonnegative integer")
                key = (at, sequence)
                if last_key is not None and key <= last_key:
                    raise SimulationError(
                        "events must be strictly ordered by timestamp and sequence"
                    )
                last_key = key
                advance_expiries(at)
                order_id = _text(item["order_id"], "order id")
                if kind == "submit":
                    if order_id in orders:
                        raise SimulationError("duplicate order id")
                    side = item["side"]
                    if not isinstance(side, str) or side not in {"buy", "sell"}:
                        raise SimulationError("side must be buy or sell")
                    quantity = _decimal(item["quantity"], "quantity", positive=True)
                    if profile is not None:
                        profile.require_quantity(quantity)
                    orders[order_id] = {"side": side, "remaining": quantity, "status": "open"}
                    details = {"side": side, "quantity": str(quantity)}
                    if "expires_at" in item:
                        expires_at = _instant(item["expires_at"], "expires_at")
                        if expires_at <= at:
                            raise SimulationError("expires_at must be later than submit time")
                        orders[order_id]["expires_at"] = expires_at
                        details["expires_at"] = expires_at.isoformat()
                        heappush(expiries, (expires_at, len(orders), order_id))
                elif kind == "cancel":
                    order = orders.get(order_id)
                    if order is None or order["status"] != "open":
                        raise SimulationError("cannot cancel an unknown or closed order")
                    order["status"] = "cancelled"
                    details = {}
                else:
                    order = orders.get(order_id)
                    if order is None or order["status"] != "open":
                        raise SimulationError("cannot fill an unknown or closed order")
                    for field in ("effective_at", "available_at", "ingested_at"):
                        if _instant(item[field], field) > at:
                            raise SimulationError(
                                "fill references information unavailable at fill time"
                            )
                    quantity = _decimal(item["quantity"], "quantity", positive=True)
                    price = _decimal(item["price"], "price", positive=True)
                    fee = _decimal(item["fee"], "fee")
                    if profile is not None:
                        profile.require_quantity(quantity)
                        profile.require_price(price)
                    if quantity > order["remaining"]:
                        raise SimulationError("fill exceeds remaining order quantity")
                    notional = quantity * price
                    if order["side"] == "buy":
                        if notional + fee > cash:
                            raise SimulationError("insufficient cash for supplied fill")
                        cash -= notional + fee
                        positions += quantity
                        lots.append((quantity, price))
                        open_cost_basis += notional
                    else:
                        if quantity > positions:
                            raise SimulationError("short selling is not supported")
                        if cash + notional < fee:
                            raise SimulationError("insufficient cash for supplied fee")
                        cash += notional - fee
                        positions -= quantity
                        to_close = quantity
                        closed_basis = Decimal(0)
                        while to_close:
                            lot_quantity, lot_price = lots.popleft()
                            closed = min(to_close, lot_quantity)
                            closed_basis += closed * lot_price
                            to_close -= closed
                            if closed < lot_quantity:
                                lots.appendleft((lot_quantity - closed, lot_price))
                        open_cost_basis -= closed_basis
                        gross_realized += notional - closed_basis
                    total_fees += fee
                    order["remaining"] -= quantity
                    if not order["remaining"]:
                        order["status"] = "filled"
                    details = {
                        "side": order["side"],
                        "quantity": str(quantity),
                        "price": str(price),
                        "fee": str(fee),
                        **{
                            field: _instant(item[field], field).isoformat()
                            for field in ("effective_at", "available_at", "ingested_at")
                        },
                    }
                trace.append(
                    {
                        "event_id": event_id,
                        "type": kind,
                        "at": at.isoformat(),
                        "sequence": sequence,
                        "order_id": order_id,
                        "order_status": orders[order_id]["status"],
                        "remaining": str(orders[order_id]["remaining"]),
                        "cash": str(cash),
                        "position": str(positions),
                        "details": details,
                    }
                )
            pnl_when_flat = str(cash - initial_cash) if not positions else None
            mark_report = None
            unrealized = Decimal(0) if not positions else None
            equity = cash if not positions else None
            economic_pnl = cash - initial_cash if not positions else None
            if "mark" in data:
                mark = _fields(
                    data["mark"], {"at", "effective_at", "available_at", "ingested_at", "price"}
                )
                mark_at = _instant(mark["at"], "mark at")
                if last_key is not None and mark_at < last_key[0]:
                    raise SimulationError("mark cannot precede the final event")
                clocks = {
                    field: _instant(mark[field], field)
                    for field in ("effective_at", "available_at", "ingested_at")
                }
                if any(clock > mark_at for clock in clocks.values()):
                    raise SimulationError("mark references information unavailable at mark time")
                mark_price = _decimal(mark["price"], "mark price", positive=True)
                advance_expiries(mark_at)
                mark_report = {
                    "at": mark_at.isoformat(),
                    **{name: instant.isoformat() for name, instant in clocks.items()},
                    "price": str(mark_price),
                }
                unrealized = positions * mark_price - open_cost_basis
                equity = cash + positions * mark_price
                economic_pnl = equity - initial_cash
            # unrealized and economic_pnl are known together: flat, or marked
            if unrealized is not None and economic_pnl != gross_realized + unrealized - total_fees:
                raise SimulationError("accounting reconciliation failed")
    except DecimalException:
        raise SimulationError("scenario arithmetic exceeds exact precision") from None
    return {
        "mode": "hypothetical_fill_tape",
        "instrument": instrument,
        "profile": profile.to_dict() if profile is not None else None,
        "currency": currency,
        "initial_cash": str(initial_cash),
        "cash": str(cash),
        "position": str(positions),
        "total_fees": str(total_fees),
        "pnl_when_flat": pnl_when_flat,
        "accounting": {
            "cost_basis_method": "fifo_gross",
            "fee_treatment": "expense_all_fees_separately",
            "gross_realized_pnl": str(gross_realized),
            "open_cost_basis": str(open_cost_basis),
            "total_fees": str(total_fees),
            "mark": mark_report,
            "gross_unrealized_pnl": str(unrealized) if unrealized is not None else None,
            "marked_equity": str(equity) if equity is not None else None,
            "economic_pnl_after_fees": str(economic_pnl) if economic_pnl is not None else None,
        },
        "orders": [
            {
                "order_id": key,
                "side": value["side"],
                "remaining": str(value["remaining"]),
                "status": value["status"],
                **(
                    {"expires_at": value["expires_at"].isoformat()} if "expires_at" in value else {}
                ),
            }
            for key, value in orders.items()
        ],
        "events": trace,
        "warnings": [
            "fills and timestamps are caller-supplied assumptions, not market evidence",
            "no order matching, slippage, settlement, corporate actions, or live execution",
            (
                "profile sessions are caller-declared and not verified against a real venue"
                if profile is not None
                else "no profile supplied; session and coverage not checked"
            ),
            "the tape does not verify how order decisions were generated",
            "declared expiries are hypothetical; no venue time-in-force rules are inferred",
            "expiry is exclusive and applied before caller events at the same instant",
            "the clock advances only to caller events and the optional final mark",
            "fees are expensed separately from gross FIFO P&L, not allocated to lots",
            "final mark is caller-supplied and hypothetical; it does not prove an executable exit",
            "mark freshness, provenance and suitability for valuation are not verified",
            "declared tick and lot increments do not establish market or venue rules",
            *(
                ["quantity increment not checked: no lot_size declared"]
                if profile is None or profile.lot_size is None
                else []
            ),
            *(
                ["fill price increment not checked: no tick_size declared"]
                if profile is None or profile.tick_size is None
                else []
            ),
            "a final valuation mark is not checked against the fill tick increment",
            "open positions without a final mark have unknown unrealized and economic P&L",
        ],
    }
