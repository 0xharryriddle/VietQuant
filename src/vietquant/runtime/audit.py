"""Check a recorded trading session against invariants it must satisfy.

:func:`audit_recording` reads what a node recorded with ``record.kinds: "all"`` (market data,
orders, fills, positions, account, logs) in one ``ts_init`` pass and verifies, for every event,
properties that hold in a correct run whatever the strategy did:

========================  ==========================================================================
check                     a violation is
========================  ==========================================================================
``order_lifecycle``       an order whose first event is not ``submitted`` / ``rejected``, an event
                          after a terminal state, or ``filled`` going down or above the quantity
``fill_has_order``        a fill of an order that was not acknowledged by the instant of the fill,
                          on another side or instrument than its order, or stamped before the
                          acknowledgement (by a whole second or millisecond where the stamps are
                          that coarse)
``fill_after_close``      a fill stamped (venue time) after the order was canceled, expired or
                          rejected
``fill_quantity``         fills of one order adding up to more than its quantity, or a final
                          ``filled`` that differs from the sum of its fills
``fill_price``            a buy filled above its limit or a sell below it
``fill_liquidity``        with ``expect_maker``: a fill that took liquidity
``fill_fee``              a fee that differs from the rules' fee schedule for that fill
``fill_market``           a fill with no market event at its venue time that could have filled it:
                          a trade at or through the price, or a book / quote touching it.  A
                          taker fill may also take the touch standing at that time
``position``              a position event whose quantity is not the running sum of the fills
                          (one position event follows each fill)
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

A venue matches on one of two clocks: ``"exchange"`` (``ts_event`` of the market data: a broker,
and the simulated venue by default) or ``"arrival"`` (``ts_init``, the local clock:
``match_clock="arrival"`` and recordings older than the exchange clock).  A fill's ``ts_event``
is on that clock, so ``fill_market`` and the markouts look for market events by the same stamp.
A recording does not name its clock; unless ``match_clock`` (or ``venue.match_clock`` of the
config) does, the audit takes the one on which more fills have a market event behind them, one
clock for the whole recording, and reports it as ``match_clock``.  Submissions, the reference
age and the order rate are the runtime's own and always on the arrival clock.  Events of one
``ts_init`` are judged together: the files of a recording do not keep their order.
"""

from __future__ import annotations

import heapq
import math
from bisect import bisect_left, bisect_right
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, NamedTuple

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
_CLOCKS = ("exchange", "arrival")  # the first wins a tie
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
    instrument: str
    accepted: bool = False
    ack_ns: int | None = None  # the venue's stamp of its acknowledgement
    trade_ids: set[str] = field(default_factory=set)
    terminal: OrderState | None = None
    closed_ns: int | None = None
    filled: Decimal = _ZERO
    fill_sum: Decimal = _ZERO
    at_venue: bool = False  # the venue named it: it passed the risk engine
    # the version before the last amendment, which a fill of that instant may still follow
    amended_ns: int | None = None
    old_quantity: Decimal = _ZERO
    old_price: Decimal | None = None


class _State(NamedTuple):
    """The market of one instrument as one event left it."""

    ts_init: int
    ts_event: int
    bid: Decimal | None
    ask: Decimal | None
    trade: Decimal | None  # the price, when the event is a trade
    newest: int  # the latest ts_event of this state and all before it

    def stamp(self, clock: str) -> int:
        return self.ts_init if clock == "arrival" else self.ts_event

    def touch(self, side: Side) -> Decimal | None:
        """The best price a taker of ``side`` meets."""
        return self.ask if side is Side.BUY else self.bid


def _grain(ts: int) -> int:
    """The resolution a stamp shows: a broker may give whole seconds or milliseconds."""
    return _NS if ts % _NS == 0 else 1_000_000 if ts % 1_000_000 == 0 else 1


def _reaches(fill: FillEvent, price: Decimal | None) -> bool:
    """Whether a market price fills ``fill``: at or below a buy, at or above a sell."""
    if price is None:
        return False
    return price <= fill.price if fill.side is Side.BUY else price >= fill.price


def _backs(state: _State, fill: FillEvent, clock: str, window_ns: int) -> bool:
    """Whether ``state`` is a market event at the fill's venue time on ``clock`` that could have
    filled it."""
    if not fill.ts_event - window_ns <= state.stamp(clock) <= fill.ts_event:
        return False
    return _reaches(fill, state.trade) or _reaches(fill, state.touch(fill.side))


class _Touch:
    """Recent market states of one instrument, to justify a fill at its venue time."""

    def __init__(self, keep_ns: int) -> None:
        self.keep_ns = keep_ns
        self.book = OrderBook()
        self.bid: Decimal | None = None
        self.ask: Decimal | None = None
        self.recent: deque[_State] = deque()

    def add(self, event: Event, trade: Decimal | None = None) -> _State:
        newest = max(event.ts_event, self.recent[-1].newest) if self.recent else event.ts_event
        state = _State(event.ts_init, event.ts_event, self.bid, self.ask, trade, newest)
        self.recent.append(state)
        # one state older than the horizon stays: it still stands there
        while len(self.recent) > 1 and self.recent[1].ts_init < event.ts_init - self.keep_ns:
            self.recent.popleft()
        return state

    @property
    def mid(self) -> Decimal | None:
        if self.bid is None or self.ask is None:
            return None
        return (self.bid + self.ask) / 2

    def justifies(self, fill: FillEvent, clock: str, window_ns: int) -> bool:
        ts = fill.ts_event
        taker = fill.liquidity in ("taker", "")  # some brokers do not say
        standing: _State | None = None  # the latest state before the fill's time
        for state in reversed(self.recent):
            if _backs(state, fill, clock, window_ns):
                return True
            stamp = state.stamp(clock)
            if taker and stamp < ts and (standing is None or stamp > standing.stamp(clock)):
                standing = state
            # nothing further back is stamped later
            newest = state.ts_init if clock == "arrival" else state.newest
            if newest < ts - window_ns and (
                not taker or (standing is not None and standing.stamp(clock) >= newest)
            ):
                break
        return standing is not None and _reaches(fill, standing.touch(fill.side))


@dataclass
class _Judged:
    fill: FillEvent
    unbacked: list[str]  # clocks on which no market event is behind it (so far)


class _Markouts:
    """Signed moves of the mid after each fill, on one clock."""

    def __init__(self) -> None:
        self.pending: dict[str, list[tuple[int, int, int, Side, Decimal, str]]] = {}
        self.values: dict[int, list[float]] = {h: [] for h in _MARKOUTS_S}
        self._seq = 0

    def add(self, key: str, fill: FillEvent) -> None:
        heap = self.pending.setdefault(key, [])
        for h in _MARKOUTS_S:
            self._seq += 1
            entry = (fill.ts_event + h * _NS, self._seq, h, fill.side, fill.price, fill.instrument)
            heapq.heappush(heap, entry)

    def settle(self, key: str, now: int, touches: Mapping[str, _Touch]) -> None:
        heap = self.pending.get(key)
        while heap and heap[0][0] <= now:
            _, _, h, side, price, instrument = heapq.heappop(heap)
            value = touches[instrument].mid
            if value is not None:
                sign = 1.0 if side is Side.BUY else -1.0
                self.values[h].append(sign * float((value - price) / price) * 1e4)


def options_from_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """:func:`audit_events` options implied by the node config that produced a recording: the
    account's initial cash, ``risk.max_position_by_instrument`` and ``max_orders_per_second``,
    the reference of every ``cross_venue_maker`` (with its ``max_ref_age_s``) and
    ``expect_maker`` when every strategy is one (its quotes are post-only), and
    ``venue.match_clock`` when the config names it.  Rules are not in a config; pass them
    separately."""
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
    venue = config.get("venue") or {}
    if venue.get("match_clock") is not None:
        options["match_clock"] = str(venue["match_clock"])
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
    match_clock: str | None = None,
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
    response latency), and how long after its report a fill waits for its market event.

    ``fill_market`` looks for the market event behind a fill at the fill's venue time
    (``ts_event``) on ``match_clock`` (``"exchange"``, ``"arrival"``, or ``None`` to tell from
    the recording; see the module docstring).  The default ``fill_window_s=0`` asks for that
    exact stamp.  A venue that stamps a fill a little after its market event (a paper session of
    an old version, matched on the arrival clock) needs that delay as ``fill_window_s`` (events
    in ``[ts_event - fill_window_s, ts_event]`` count).  ``cash_tolerance`` absorbs the
    rounding of the ledger's 28-digit decimal arithmetic (average prices are quotients)."""
    if match_clock not in (None, *_CLOCKS):
        raise ValueError(f"match_clock must be one of {list(_CLOCKS)}, got {match_clock!r}")
    clocks = _CLOCKS if match_clock is None else (match_clock,)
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
    in_kind_fees = _ZERO  # paid out of a holding, not in cash
    fills_n = maker_n = 0
    cash: Decimal | None = None
    judged: list[_Judged] = []
    # per instrument and clock, the fills still without their market event, by their stamp
    waiting: dict[str, dict[str, tuple[list[int], list[_Judged]]]] = {}
    markouts = {clock: _Markouts() for clock in clocks}
    # the running position after each fill that no position event has shown yet
    unshown: dict[str, deque[Decimal]] = {}
    shown: dict[str, Decimal] = {}
    settled: dict[str, Decimal] = {}
    # of the current ts_init, judged once all of its events are in
    new_fills: list[FillEvent] = []
    submitted: list[OrderEvent] = []
    first_ts = last_ts = None
    limit = examples

    def touch(instrument: str) -> _Touch:
        found = touches.get(instrument)
        if found is None:
            found = touches[instrument] = _Touch(keep_ns)
        return found

    def close_instant(ts: int) -> None:
        for order in submitted:
            ref = refs[order.instrument]
            c = checks["reference_age"]
            c.checked += 1
            changed = ref_changed.get(ref)
            if changed is None or ts - changed > max_age_ns:
                age = "never" if changed is None else f"{(ts - changed) / _NS:.3f} s"
                c.fail(f"{order.client_order_id} submitted with {ref} unchanged for {age}", limit)
        submitted.clear()
        for fill in new_fills:
            _on_fill(fill, orders, checks, limit, expect_maker)
        new_fills.clear()

    def market(event: Event, instrument: str, trade: Decimal | None = None) -> None:
        state = touch(instrument).add(event, trade)
        for clock, (stamps, fills) in waiting.get(instrument, {}).items():
            stamp = state.stamp(clock)
            i = bisect_left(stamps, stamp)
            while i < len(stamps) and stamps[i] <= stamp + window_ns:
                j = fills[i]
                if j.fill.ts_init >= event.ts_init - keep_ns and _backs(
                    state, j.fill, clock, window_ns
                ):
                    j.unbacked.remove(clock)
                    del stamps[i], fills[i]
                else:
                    i += 1

    def quoted(event: Event, instrument: str) -> None:
        market(event, instrument)
        mid = touch(instrument).mid
        if instrument in watched_refs and mid is not None and mid != ref_mid.get(instrument):
            ref_mid[instrument] = mid
            ref_changed[instrument] = event.ts_init

    for event in events:
        ts = event.ts_init
        if ts != last_ts:
            if last_ts is not None:
                close_instant(last_ts)
            first_ts = ts if first_ts is None else first_ts
            last_ts = ts
        # markouts: the mid as it stood before this event, on each clock
        if "arrival" in markouts:
            markouts["arrival"].settle("", ts, touches)  # one clock for all instruments
        kind = type(event)
        if "exchange" in markouts and (
            kind is TradeTick or kind is QuoteTick or kind is BookSnapshot or kind is BookDelta
        ):
            markouts["exchange"].settle(event.instrument, event.ts_event, touches)  # type: ignore[attr-defined]
        if kind is TradeTick:
            if not event.off_book:  # type: ignore[attr-defined]  # no price of the book
                market(event, event.instrument, event.price)  # type: ignore[attr-defined]
        elif kind is QuoteTick:
            instrument = event.instrument  # type: ignore[attr-defined]
            t = touch(instrument)
            t.bid, t.ask = event.bid, event.ask  # type: ignore[attr-defined]
            quoted(event, instrument)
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
            quoted(event, instrument)
        elif kind is OrderEvent:
            _on_order(event, orders, checks, limit)  # type: ignore[arg-type]
            if event.state is OrderState.SUBMITTED and event.instrument in refs:  # type: ignore[attr-defined]
                submitted.append(event)  # type: ignore[arg-type]
        elif kind is FillEvent:
            fill: FillEvent = event  # type: ignore[assignment]
            fills_n += 1
            maker_n += fill.liquidity == "maker"
            notional = fill.price * fill.quantity
            fees += fill.fee
            new_fills.append(fill)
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
            found = touch(fill.instrument)
            j = _Judged(fill, [c for c in clocks if not found.justifies(fill, c, window_ns)])
            judged.append(j)
            for clock in j.unbacked:
                per_clock = waiting.setdefault(fill.instrument, {})
                stamps, fills = per_clock.setdefault(clock, ([], []))
                i = bisect_right(stamps, fill.ts_event)
                stamps.insert(i, fill.ts_event)
                fills.insert(i, j)
            moved = {fill.instrument: fill.quantity * fill.side.sign}
            if fill.fee_quantity:  # the fee left a holding (spot): that moves a position too
                held = fill.fee_instrument
                moved[held] = moved.get(held, _ZERO) - fill.fee_quantity
                in_kind_fees += fill.fee
            for instrument, delta in moved.items():
                positions[instrument] = positions.get(instrument, _ZERO) + delta
                unshown.setdefault(instrument, deque()).append(positions[instrument])
            for clock in clocks:
                markouts[clock].add("" if clock == "arrival" else fill.instrument, fill)
        elif kind is PositionEvent:
            pos: PositionEvent = event  # type: ignore[assignment]
            c = checks["position"]
            c.checked += 1
            due = unshown.get(pos.instrument)
            last = shown.get(pos.instrument, _ZERO)
            if due and pos.quantity == due[0]:
                shown[pos.instrument] = due.popleft()
            elif pos.quantity != last or (
                # while a fill's position is due, only a release of settled shares may come first
                due and pos.settled <= settled.get(pos.instrument, _ZERO)
            ):
                expected = due[0] if due else last
                c.fail(f"{pos.instrument} at {ts}: {pos.quantity}, fills sum to {expected}", limit)
            settled[pos.instrument] = pos.settled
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

    if last_ts is not None:
        close_instant(last_ts)
    # one clock for the whole recording: the one that explains more of its fills
    clock = min(clocks, key=lambda c: sum(c in j.unbacked for j in judged))
    c = checks["fill_market"]
    for j in judged:
        c.checked += 1
        if clock in j.unbacked:
            f = j.fill
            c.fail(
                f"{f.client_order_id}: {f.side.value} {f.quantity} @ {f.price} at {f.ts_event} "
                "has no trade or touch behind it",
                limit,
            )
    # the ledger sends a position and an account event per fill: with either in the recording,
    # a fill no position shows was not booked
    if peak or cash is not None:
        for instrument, due in unshown.items():
            if due:
                checks["position"].fail(
                    f"{instrument}: {len(due)} fills shown by no position; "
                    f"they sum to {positions[instrument]}",
                    limit,
                )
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
        want_cash = start + booked + spot_flow - (fees - in_kind_fees)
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
        "match_clock": clock,
    }
    for h, values in markouts[clock].values.items():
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
        order = orders[cid] = _Order(
            event.side, event.quantity, event.price, event.ts_init, event.instrument
        )
        if event.state not in (OrderState.SUBMITTED, OrderState.REJECTED):
            c.fail(f"{cid}: first event is {event.state.value}", limit)
    elif order.terminal is not None:
        c.fail(f"{cid}: {event.state.value} after {order.terminal.value}", limit)
    if event.filled < order.filled or event.filled > event.quantity:
        c.fail(f"{cid}: filled {order.filled} -> {event.filled} of {event.quantity}", limit)
    order.filled = event.filled
    if event.venue_order_id:
        order.at_venue = True
    price = order.price if event.price is None else event.price
    if (event.quantity, price) != (order.quantity, order.price):
        order.amended_ns = event.ts_init
        order.old_quantity, order.old_price = order.quantity, order.price
        order.quantity, order.price = event.quantity, price
    if event.state not in (OrderState.SUBMITTED, OrderState.REJECTED):
        order.accepted = True
    if event.state is OrderState.ACCEPTED and order.ack_ns is None:
        order.ack_ns = event.ts_event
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
    elif fill.side is not order.side or fill.instrument != order.instrument:
        c.fail(
            f"{cid}: {fill.side.value} of {fill.instrument} for a {order.side.value} order "
            f"of {order.instrument}",
            limit,
        )
    elif order.ack_ns is not None and (
        fill.ts_event + max(_grain(fill.ts_event), _grain(order.ack_ns)) <= order.ack_ns
    ):
        c.fail(f"{cid}: fill at {fill.ts_event} before the ack at {order.ack_ns}", limit)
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
    quantity, limits = order.quantity, [order.price]
    if order.amended_ns == fill.ts_init:  # amended in this instant: before or after the fill
        quantity = max(quantity, order.old_quantity)
        limits.append(order.old_price)
    c = checks["fill_quantity"]
    c.checked += 1
    order.fill_sum += fill.quantity
    if fill.trade_id and fill.trade_id in order.trade_ids:
        c.fail(f"{cid}: execution {fill.trade_id} booked twice", limit)
    elif order.fill_sum > quantity:
        c.fail(f"{cid}: fills sum to {order.fill_sum} of {quantity}", limit)
    order.trade_ids.add(fill.trade_id)
    c = checks["fill_price"]
    c.checked += 1
    buy = fill.side is Side.BUY
    if all(p is not None and (fill.price > p if buy else fill.price < p) for p in limits):
        c.fail(f"{cid}: {fill.side.value} at {fill.price} beyond limit {order.price}", limit)
    if expect_maker:
        c = checks["fill_liquidity"]
        c.checked += 1
        if fill.liquidity != "maker":
            c.fail(f"{cid}: liquidity {fill.liquidity!r}", limit)
