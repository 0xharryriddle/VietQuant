"""Check a recorded trading session against invariants it must satisfy.

:func:`audit_recording` reads what a node recorded with ``record.kinds: "all"`` (market data,
orders, fills, positions, account, logs) in one ``ts_init`` pass and verifies, for every event,
properties that hold in a correct run whatever the strategy did:

========================  ==========================================================================
check                     a violation is
========================  ==========================================================================
``order_lifecycle``       an order whose first event is not ``submitted`` / ``rejected``, an event
                          after a terminal state, or ``filled`` going down or above the quantity
``fill_has_order``        a fill of an order that was never acknowledged before it
``fill_after_close``      a fill stamped (venue time) after the order was canceled, expired or
                          rejected
``fill_quantity``         fills of one order adding up to more than its quantity, or a final
                          ``filled`` that differs from the sum of its fills
``fill_price``            a buy filled above its limit or a sell below it
``fill_liquidity``        with ``expect_maker``: a fill that took liquidity
``fill_fee``              a fee that differs from the rules' fee schedule for that fill
``fill_market``           a fill with no market event at its venue time that could have filled it:
                          a trade at or through the price, or a book / quote touching it
``position``              a position event whose quantity is not the running sum of the fills
``position_limit``        with ``max_position``: a position larger than the limit
``order_rate``            with ``max_orders_per_second``: more orders reaching the venue (past the
                          risk engine) in one second
``reference_age``         with ``references``: an order submitted while the reference mid had not
                          changed for longer than ``max_ref_age_s``
``cash``                  the final cash differs from initial cash minus fees, plus realized P&L of
                          margined instruments, minus the cost of buys and plus the proceeds of
                          sells of the others (a session without financing or funding payments)
========================  ==========================================================================

The report also carries statistics (orders, fills, turnover, fees, realized and marked P&L,
largest position, fill markouts against the later mid).  It is a check of the record, not of
the venue: a paper session's fills come from the simulator's queue model, so a clean report says
the run is internally consistent and that every fill had a market event behind it, not that a
real exchange would have filled the same orders.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

from vietquant.core.domain import Side
from vietquant.markets.base import MarketRules
from vietquant.runtime.cache import OrderBook
from vietquant.runtime.events import (
    AccountEvent,
    BookDelta,
    BookSnapshot,
    Event,
    FillEvent,
    OrderEvent,
    OrderState,
    PositionEvent,
    QuoteTick,
    TradeTick,
)
from vietquant.runtime.replay import merge_events, read_jsonl

__all__ = [
    "AuditCheck",
    "AuditReport",
    "audit_events",
    "audit_recording",
    "options_from_config",
]

_ZERO = Decimal(0)
_NS = 1_000_000_000
_CHECKS = (
    "order_lifecycle",
    "fill_has_order",
    "fill_after_close",
    "fill_quantity",
    "fill_price",
    "fill_liquidity",
    "fill_fee",
    "fill_market",
    "position",
    "position_limit",
    "order_rate",
    "reference_age",
    "cash",
)
_MARKOUTS_S = (1, 10, 60)
_MARKET_KINDS = frozenset({"book", "book_delta", "quote", "trade", "bar", "status", "funding"})


@dataclass
class AuditCheck:
    """One invariant: how many events it looked at, how many broke it, the first few."""

    name: str
    checked: int = 0
    violations: int = 0
    examples: list[str] = field(default_factory=list)
    enabled: bool = True

    def fail(self, message: str, limit: int) -> None:
        self.violations += 1
        if len(self.examples) < limit:
            self.examples.append(message)

    @property
    def ok(self) -> bool:
        return self.violations == 0


@dataclass
class AuditReport:
    """Checks in a fixed order plus run statistics; ``ok`` when no enabled check failed."""

    checks: list[AuditCheck]
    stats: dict[str, Any]

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.checks if c.enabled)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "checks": {
                c.name: {
                    "enabled": c.enabled,
                    "checked": c.checked,
                    "violations": c.violations,
                    "examples": list(c.examples),
                }
                for c in self.checks
            },
            "stats": self.stats,
        }

    def format_text(self) -> str:
        lines = [f"{'check':18} {'checked':>9} {'violations':>10}"]
        for c in self.checks:
            if not c.enabled:
                lines.append(f"{c.name:18} {'off':>9}")
                continue
            lines.append(f"{c.name:18} {c.checked:9d} {c.violations:10d}")
            lines += [f"    {text}" for text in c.examples]
        lines.append("result: " + ("all checks passed" if self.ok else "VIOLATIONS"))
        width = max(len(k) for k in self.stats) if self.stats else 0
        lines += [f"{key:{width}}  {value}" for key, value in self.stats.items()]
        return "\n".join(lines)


@dataclass
class _Order:
    side: Side
    quantity: Decimal
    price: Decimal | None
    submitted_ns: int
    accepted: bool = False
    terminal: OrderState | None = None
    closed_ns: int | None = None
    filled: Decimal = _ZERO
    fill_sum: Decimal = _ZERO
    at_venue: bool = False  # the venue named it: it passed the risk engine


class _Touch:
    """Recent market states of one instrument, to justify a fill at its venue time."""

    def __init__(self, keep_ns: int) -> None:
        self.keep_ns = keep_ns
        self.book = OrderBook()
        self.bid: Decimal | None = None
        self.ask: Decimal | None = None
        # (ts_init, best bid, best ask, trade price or None)
        self.recent: deque[tuple[int, Decimal | None, Decimal | None, Decimal | None]] = deque()

    def add(self, ts: int, trade: Decimal | None = None) -> None:
        self.recent.append((ts, self.bid, self.ask, trade))
        while self.recent and self.recent[0][0] < ts - self.keep_ns:
            self.recent.popleft()

    @property
    def mid(self) -> Decimal | None:
        if self.bid is None or self.ask is None:
            return None
        return (self.bid + self.ask) / 2

    def justifies(self, ts: int, side: Side, price: Decimal, window_ns: int) -> bool:
        for at, bid, ask, trade in reversed(self.recent):
            if at < ts - window_ns:
                return False
            if at > ts:
                continue
            if side is Side.BUY:
                if (trade is not None and trade <= price) or (ask is not None and ask <= price):
                    return True
            elif (trade is not None and trade >= price) or (bid is not None and bid >= price):
                return True
        return False


def options_from_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """:func:`audit_events` options implied by the node config that produced a recording: the
    account's initial cash, ``risk.max_position_by_instrument`` and ``max_orders_per_second``,
    the reference of every ``cross_venue_maker`` (with its ``max_ref_age_s``) and
    ``expect_maker`` when every strategy is one (its quotes are post-only).  Rules are not in a
    config; pass them separately."""
    account = config.get("account") or {}
    risk = config.get("risk") or {}
    strategies = [s for s in config.get("strategies") or [] if isinstance(s, dict)]
    makers = [s for s in strategies if s.get("name") == "cross_venue_maker"]
    options: dict[str, Any] = {
        "initial_cash": Decimal(str(account.get("initial_cash", "100000"))),
        "expect_maker": bool(strategies) and len(makers) == len(strategies),
    }
    limits = risk.get("max_position_by_instrument")
    if limits:
        options["max_position"] = {k: Decimal(str(v)) for k, v in limits.items()}
    elif risk.get("max_position") is not None:
        cap = Decimal(str(risk["max_position"]))
        traded = {str((s.get("params") or {}).get("instrument", "")) for s in strategies}
        options["max_position"] = {i: cap for i in traded if i}
    if risk.get("max_orders_per_second") is not None:
        options["max_orders_per_second"] = int(risk["max_orders_per_second"])
    refs: dict[str, str] = {}
    ages = []
    for entry in makers:
        params = entry.get("params") or {}
        instrument = params.get("instrument") or (entry.get("instruments") or [None])[0]
        if instrument and params.get("reference"):
            refs[str(instrument)] = str(params["reference"])
            ages.append(float(params.get("max_ref_age_s", 5.0)))
    if refs and all(age > 0 for age in ages):
        options["references"] = refs
        options["max_ref_age_s"] = max(ages)
    return options


def audit_recording(
    paths: Sequence[str | Path] | str | Path,
    **options: Any,
) -> AuditReport:
    """Audit the JSONL(.gz) files or recorder directories in ``paths``; see :func:`audit_events`
    for ``options``.

    Market-data files are streamed and must be sorted by ``ts_init``, as for a replay.  The
    outputs of a run (orders, fills, positions, account, logs, timers) are small; each of those
    files is read whole and sorted by ``ts_init`` (stably), so a recording whose venue reports
    were stamped a few milliseconds out of order can still be checked."""
    sources: list[Iterable[Event] | Path] = []
    for item in [paths] if isinstance(paths, str | Path) else paths:
        root = Path(item)
        files = (
            sorted([*root.rglob("*.jsonl"), *root.rglob("*.jsonl.gz")]) if root.is_dir() else [root]
        )
        for file in files:
            kind = file.name.split("__", 1)[0].split(".", 1)[0]
            if kind == "timer":
                continue  # nothing to check, and the largest output file
            if kind in _MARKET_KINDS:
                sources.append(file)
            else:
                sources.append(sorted(read_jsonl(file), key=lambda e: e.ts_init))
    if not sources:
        raise ValueError(f"no .jsonl or .jsonl.gz files in {paths}")
    return audit_events(merge_events(*sources), **options)


def audit_events(
    events: Iterable[Event],
    *,
    rules: Mapping[str, MarketRules] | Callable[[str], MarketRules] | None = None,
    initial_cash: Decimal | int | str | None = None,
    max_position: Mapping[str, Decimal | int | str] | None = None,
    max_orders_per_second: int | None = None,
    expect_maker: bool = False,
    references: Mapping[str, str] | None = None,
    max_ref_age_s: float = 5.0,
    ref_age_slack_s: float = 0.0,
    keep_s: float = 5.0,
    fill_window_s: float = 0.0,
    cash_tolerance: Decimal | str = "1e-9",
    examples: int = 5,
) -> AuditReport:
    """Run every check over ``events`` (sorted by ``ts_init``).

    ``rules`` (instrument → :class:`MarketRules`) enables ``fill_fee``; ``rules`` with
    ``initial_cash`` the cash check; ``max_position`` (instrument → absolute quantity)
    ``position_limit``; ``max_orders_per_second`` ``order_rate`` (orders that reached the venue,
    across all instruments, in any window of one second: an order the risk engine refused has no
    venue order id and does not count); ``references`` (traded instrument → reference
    instrument) ``reference_age``, which allows ``max_ref_age_s`` plus ``ref_age_slack_s``.
    ``keep_s`` is how far back market states are kept to match a fill's venue time (at least the
    response latency).

    ``fill_market`` looks for the market event behind a fill at the fill's venue time
    (``ts_event``).  A backtest stamps a fill with the ``ts_init`` of the event that caused it, so
    the default ``fill_window_s=0`` asks for that exact time.  A paper venue stamps it with the
    wall clock when it handled the event, a little later; give that delay as ``fill_window_s``
    (events in ``[ts_event - fill_window_s, ts_event]`` count).  ``cash_tolerance`` absorbs the
    rounding of the ledger's 28-digit decimal arithmetic (average prices are quotients)."""
    checks = {name: AuditCheck(name) for name in _CHECKS}
    checks["fill_liquidity"].enabled = expect_maker
    checks["fill_fee"].enabled = rules is not None
    checks["position_limit"].enabled = max_position is not None
    checks["order_rate"].enabled = max_orders_per_second is not None
    checks["reference_age"].enabled = bool(references)
    checks["cash"].enabled = initial_cash is not None and rules is not None
    get_rules: Callable[[str], MarketRules] | None
    if rules is None or callable(rules):
        get_rules = rules  # type: ignore[assignment]
    else:
        table = rules
        get_rules = table.__getitem__
    limits = {k: abs(Decimal(str(v))) for k, v in (max_position or {}).items()}
    refs = dict(references or {})
    watched_refs = set(refs.values())
    max_age_ns = int((max_ref_age_s + ref_age_slack_s) * _NS)
    keep_ns = int(keep_s * _NS)
    window_ns = int(fill_window_s * _NS)

    orders: dict[str, _Order] = {}
    touches: dict[str, _Touch] = {}
    positions: dict[str, Decimal] = {}
    peak: dict[str, Decimal] = {}
    realized: dict[str, Decimal] = {}
    avg: dict[str, Decimal] = {}
    ref_mid: dict[str, Decimal] = {}
    ref_changed: dict[str, int] = {}
    tolerance = Decimal(cash_tolerance)
    fees = _ZERO
    turnover = _ZERO
    spot_flow = _ZERO  # cash paid for / received from fills of instruments that are not margined
    margined: set[str] = set()
    fills_n = maker_n = 0
    cash: Decimal | None = None
    pending: deque[tuple[int, int, str, Side, Decimal]] = deque()  # (due, h, inst, side, px)
    unjustified: deque[FillEvent] = deque()
    markouts: dict[int, list[float]] = {h: [] for h in _MARKOUTS_S}
    first_ts = last_ts = None
    limit = examples

    def touch(instrument: str) -> _Touch:
        found = touches.get(instrument)
        if found is None:
            found = touches[instrument] = _Touch(keep_ns)
        return found

    def justify(now: int | None) -> None:
        # A fill can be recorded before the market event stamped with its venue time (same
        # ts_init, no response latency), so it is judged once time has moved past that stamp.
        c = checks["fill_market"]
        while unjustified and (now is None or unjustified[0].ts_event < now):
            fill = unjustified.popleft()
            c.checked += 1
            if not touch(fill.instrument).justifies(
                fill.ts_event, fill.side, fill.price, window_ns
            ):
                c.fail(
                    f"{fill.client_order_id}: {fill.side.value} {fill.quantity} @ {fill.price} "
                    f"at {fill.ts_event} has no trade or touch behind it",
                    limit,
                )

    def settle(now: int) -> None:
        while pending and pending[0][0] <= now:
            _, h, instrument, side, price = pending.popleft()
            mid = touch(instrument).mid
            if mid is not None:
                sign = 1.0 if side is Side.BUY else -1.0
                markouts[h].append(sign * float((mid - price) / price) * 1e4)

    for event in events:
        ts = event.ts_init
        first_ts = ts if first_ts is None else first_ts
        last_ts = ts
        settle(ts)
        if unjustified:
            justify(ts)
        kind = type(event)
        if kind is TradeTick:
            t = touch(event.instrument)  # type: ignore[attr-defined]
            t.add(ts, event.price)  # type: ignore[attr-defined]
        elif kind is QuoteTick:
            instrument = event.instrument  # type: ignore[attr-defined]
            t = touch(instrument)
            t.bid, t.ask = event.bid, event.ask  # type: ignore[attr-defined]
            t.add(ts)
            if (
                instrument in watched_refs
                and t.mid is not None
                and t.mid != ref_mid.get(instrument)
            ):
                ref_mid[instrument] = t.mid
                ref_changed[instrument] = ts
        elif kind is BookSnapshot or kind is BookDelta:
            instrument = event.instrument  # type: ignore[attr-defined]
            t = touch(instrument)
            if kind is BookSnapshot:
                t.book.apply_snapshot(event)  # type: ignore[arg-type]
            else:
                t.book.apply_delta(event)  # type: ignore[arg-type]
            bb, ba = t.book.best_bid(), t.book.best_ask()
            t.bid = None if bb is None else bb.price
            t.ask = None if ba is None else ba.price
            t.add(ts)
            if (
                instrument in watched_refs
                and t.mid is not None
                and t.mid != ref_mid.get(instrument)
            ):
                ref_mid[instrument] = t.mid
                ref_changed[instrument] = ts
        elif kind is OrderEvent:
            _on_order(event, orders, checks, limit)  # type: ignore[arg-type]
            if event.state is OrderState.SUBMITTED:  # type: ignore[attr-defined]
                ref = refs.get(event.instrument)  # type: ignore[attr-defined]
                if ref is not None:
                    c = checks["reference_age"]
                    c.checked += 1
                    changed = ref_changed.get(ref)
                    if changed is None or ts - changed > max_age_ns:
                        age = "never" if changed is None else f"{(ts - changed) / _NS:.3f} s"
                        c.fail(
                            f"{event.client_order_id} submitted with {ref} unchanged for {age}",  # type: ignore[attr-defined]
                            limit,
                        )
        elif kind is FillEvent:
            fill: FillEvent = event  # type: ignore[assignment]
            fills_n += 1
            maker_n += fill.liquidity == "maker"
            notional = fill.price * fill.quantity
            fees += fill.fee
            _on_fill(fill, orders, checks, limit, expect_maker)
            if get_rules is not None:
                c = checks["fill_fee"]
                c.checked += 1
                r = get_rules(fill.instrument)
                want = r.fees.fee(
                    fill.side,
                    fill.quantity,
                    fill.price,
                    r.multiplier,
                    maker=fill.liquidity == "maker",
                )
                notional *= r.multiplier
                if r.margin is None:
                    spot_flow += -notional if fill.side is Side.BUY else notional
                else:
                    margined.add(fill.instrument)
                if want != fill.fee:
                    c.fail(f"{fill.client_order_id}: fee {fill.fee}, schedule says {want}", limit)
            turnover += notional
            unjustified.append(fill)
            signed = fill.quantity if fill.side is Side.BUY else -fill.quantity
            positions[fill.instrument] = positions.get(fill.instrument, _ZERO) + signed
            for h in _MARKOUTS_S:
                pending.append((fill.ts_event + h * _NS, h, fill.instrument, fill.side, fill.price))
            if len(pending) > 1 and pending[-1][0] < pending[-2][0]:
                pending = deque(sorted(pending))
        elif kind is PositionEvent:
            pos: PositionEvent = event  # type: ignore[assignment]
            c = checks["position"]
            c.checked += 1
            expected = positions.get(pos.instrument, _ZERO)
            if pos.quantity != expected:
                c.fail(f"{pos.instrument} at {ts}: {pos.quantity}, fills sum to {expected}", limit)
            realized[pos.instrument] = pos.realized_pnl
            avg[pos.instrument] = pos.average_price
            peak[pos.instrument] = max(peak.get(pos.instrument, _ZERO), abs(pos.quantity))
            if max_position is not None:
                c = checks["position_limit"]
                c.checked += 1
                cap = limits.get(pos.instrument)
                if cap is not None and abs(pos.quantity) > cap:
                    c.fail(f"{pos.instrument} at {ts}: {pos.quantity} beyond {cap}", limit)
        elif kind is AccountEvent:
            cash = event.cash  # type: ignore[attr-defined]

    justify(None)
    sent = sorted(o.submitted_ns for o in orders.values() if o.at_venue)
    window: deque[int] = deque()
    max_rate = 0
    c = checks["order_rate"]
    for ts in sent:
        window.append(ts)
        while window[0] <= ts - _NS:
            window.popleft()
        max_rate = max(max_rate, len(window))
        if max_orders_per_second is not None:
            c.checked += 1
            if len(window) > max_orders_per_second:
                c.fail(f"{len(window)} orders reached the venue in the second before {ts}", limit)
    for _cid, order in orders.items():
        if order.terminal is OrderState.FILLED or order.fill_sum:
            c = checks["fill_quantity"]
            if order.terminal is not None and order.fill_sum != order.filled:
                c.fail(f"{_cid}: filled {order.filled}, fills sum to {order.fill_sum}", limit)
    realized_total = sum(realized.values(), _ZERO)
    if checks["cash"].enabled:
        c = checks["cash"]
        c.checked += 1
        start = Decimal(str(initial_cash))
        booked = sum((realized.get(i, _ZERO) for i in margined), _ZERO)
        want_cash = start + booked + spot_flow - fees
        if cash is not None and abs(cash - want_cash) > tolerance:
            c.fail(f"final cash {cash}, expected {want_cash}", limit)
    unrealized = _ZERO
    for instrument, qty in positions.items():
        mid = touch(instrument).mid
        if qty and mid is not None:
            unrealized += qty * (mid - avg.get(instrument, mid))
    stats: dict[str, Any] = {
        "span_s": round(((last_ts or 0) - (first_ts or 0)) / _NS, 1),
        "orders": len(orders),
        "orders_rejected": sum(o.terminal is OrderState.REJECTED for o in orders.values()),
        "fills": fills_n,
        "maker_share": round(maker_n / fills_n, 4) if fills_n else None,
        "turnover": str(round(turnover, 2)),
        "fees": str(round(fees, 6)),
        "realized_pnl": str(round(realized_total, 6)),
        "unrealized_pnl_at_last_mid": str(round(unrealized, 6)),
        "net_pnl": str(round(realized_total + unrealized - fees, 6)),
        "net_bps_of_turnover": round(
            float((realized_total + unrealized - fees) / turnover) * 1e4, 3
        )
        if turnover
        else None,
        "final_positions": {k: str(v) for k, v in sorted(positions.items()) if v},
        "peak_abs_position": {k: str(v) for k, v in sorted(peak.items())},
        "max_orders_in_1s": max_rate,
    }
    for h, values in markouts.items():
        if values:
            mean = sum(values) / len(values)
            sd = math.sqrt(sum((v - mean) ** 2 for v in values) / max(1, len(values) - 1))
            stats[f"markout_{h}s_bps"] = {
                "mean": round(mean, 3),
                "t": round(mean / (sd / math.sqrt(len(values))), 2) if sd > 0 else None,
                "n": len(values),
            }
    return AuditReport([checks[name] for name in _CHECKS], stats)


def _on_order(
    event: OrderEvent, orders: dict[str, _Order], checks: dict[str, AuditCheck], limit: int
) -> None:
    c = checks["order_lifecycle"]
    c.checked += 1
    cid = event.client_order_id
    order = orders.get(cid)
    if order is None:
        order = orders[cid] = _Order(event.side, event.quantity, event.price, event.ts_init)
        if event.state not in (OrderState.SUBMITTED, OrderState.REJECTED):
            c.fail(f"{cid}: first event is {event.state.value}", limit)
    elif order.terminal is not None:
        c.fail(f"{cid}: {event.state.value} after {order.terminal.value}", limit)
    if event.filled < order.filled or event.filled > event.quantity:
        c.fail(f"{cid}: filled {order.filled} -> {event.filled} of {event.quantity}", limit)
    order.filled = event.filled
    if event.venue_order_id:
        order.at_venue = True
    order.quantity = event.quantity
    if event.price is not None:
        order.price = event.price
    if event.state not in (OrderState.SUBMITTED, OrderState.REJECTED):
        order.accepted = True
    if event.state.is_terminal and order.terminal is None:
        order.terminal = event.state
        order.closed_ns = event.ts_event


def _on_fill(
    fill: FillEvent,
    orders: dict[str, _Order],
    checks: dict[str, AuditCheck],
    limit: int,
    expect_maker: bool,
) -> None:
    cid = fill.client_order_id
    order = orders.get(cid)
    c = checks["fill_has_order"]
    c.checked += 1
    if order is None or not order.accepted:
        c.fail(f"{cid}: fill before the order was acknowledged", limit)
        if order is None:
            return
    c = checks["fill_after_close"]
    c.checked += 1
    if (
        order.terminal in (OrderState.CANCELED, OrderState.EXPIRED, OrderState.REJECTED)
        and order.closed_ns is not None
        and fill.ts_event > order.closed_ns
    ):
        c.fail(
            f"{cid}: fill at {fill.ts_event} after {order.terminal.value} at {order.closed_ns}",
            limit,
        )
    c = checks["fill_quantity"]
    c.checked += 1
    order.fill_sum += fill.quantity
    if order.fill_sum > order.quantity:
        c.fail(f"{cid}: fills sum to {order.fill_sum} of {order.quantity}", limit)
    c = checks["fill_price"]
    c.checked += 1
    if order.price is not None and (
        (fill.side is Side.BUY and fill.price > order.price)
        or (fill.side is Side.SELL and fill.price < order.price)
    ):
        c.fail(f"{cid}: {fill.side.value} at {fill.price} beyond limit {order.price}", limit)
    if expect_maker:
        c = checks["fill_liquidity"]
        c.checked += 1
        if fill.liquidity != "maker":
            c.fail(f"{cid}: liquidity {fill.liquidity!r}", limit)
