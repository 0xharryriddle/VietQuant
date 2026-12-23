"""Venues: where the runtime sends orders.

A :class:`Venue` takes ``OrderRequest`` objects and reports their life cycle as
``OrderEvent`` / ``FillEvent`` (and optionally ``AccountEvent`` / ``PositionEvent``) through a
sink callable.  The runtime owns the sink; it applies every report to the OMS and ledger.

* :class:`~vietquant.runtime.venues.sim.SimulatedVenue`: matches against market data in
  backtests and replays.
* :class:`~vietquant.runtime.venues.paper.PaperVenue`: the same simulator on a live feed.
* :class:`BrokerVenue`: forwards to an :class:`~vietquant.adapters.base.Broker` and routes its
  events back.  Strategy code is synchronous, so submits and cancels are scheduled on the
  running asyncio loop; a refused send becomes a REJECTED order event (never a silent drop).
  A send whose outcome is unknown (timeout, reset, HTTP 5xx: the broker raises
  :class:`~vietquant.adapters.base.UnknownOutcome`) is not a refusal: the order stays SUBMITTED
  and the broker's ``order_status`` is queried without resubmitting.  An empty lookup is not
  a rejection, even on the last attempt (:attr:`BrokerVenue.unresolved` lists the sends whose
  queries gave up).  Until the broker confirms or refuses such an order, the venue refuses new
  orders on its instrument, except reduce-only ones on a broker that enforces reduce-only
  (``ProviderInfo.reduce_only``).  An execution report
  without a trade id is quarantined, not booked (a repeat could not be told from a second
  fill), and so is a venue report that contradicts a definite refusal: either puts the
  instrument on hold (reduce-only orders only) until two consecutive broker position snapshots
  list it and agree with the ledger (:meth:`BrokerVenue.confirm_hold`; a snapshot that could
  not be read breaks the run, and so does a restart) or the operator releases it offline; a
  reconciliation snapshot is requested.  With an order journal
  (:mod:`vietquant.runtime.orderjournal`) every send is durable before it leaves, a venue order
  id that only the placement reply names (a ``SUBMITTED`` report) is journaled as soon as the
  venue handles that report, and the unresolved sends of a previous run come back pending.  When
  it starts, before ``connect``, the venue hands every journaled order that is open or
  unresolved to the broker's optional ``restore_orders``
  (:class:`~vietquant.adapters.base.RestoredOrder`), so the broker can name that order's later
  reports and cancel it.  A broker whose event stream ends or fails before
  :meth:`BrokerVenue.stop` is a failure (``on_failure``), because no report would reach the
  runtime any more.
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from decimal import Decimal
from typing import Protocol

from vietquant.adapters._http import TransportError
from vietquant.adapters.base import (
    Broker,
    OrderRequest,
    RestoredOrder,
    UnknownOutcome,
    is_reduce_only,
)
from vietquant.core.domain import ContingencyKind
from vietquant.runtime.accounting import Accounting
from vietquant.runtime.clock import Clock
from vietquant.runtime.events import Event, FillEvent, LogEvent, OrderEvent, OrderState
from vietquant.runtime.orderjournal import DONE, JournalError, JournalOrder, OrderJournal

Sink = Callable[[Event], None]

#: Seconds before successive read-only status queries, not a deadline for accepting reports.
UNKNOWN_OUTCOME_DELAYS = (0.5, 1.0, 2.0, 4.0)
#: Recent definite refusals remembered to escalate a venue report that contradicts them, and
#: quarantined execution reports kept for inspection.
_REMEMBERED = 1024
#: Consecutive agreeing broker position snapshots that end a hold (the first one may have been
#: read before the hold began).
HOLD_CONFIRMATIONS = 2


def _remember(recent: dict[str, None], cid: str) -> None:
    """Add ``cid`` to a bounded, oldest-first record of client ids."""
    recent[cid] = None
    if len(recent) > _REMEMBERED:
        del recent[next(iter(recent))]


def _restored(entry: JournalOrder) -> RestoredOrder:
    """What a broker's ``restore_orders`` needs of a journaled order."""
    return RestoredOrder(
        client_order_id=entry.client_order_id,
        instrument=entry.instrument,
        side=entry.side,
        quantity=entry.quantity,
        order_type=entry.order_type,
        price=entry.price,
        venue_order_id=entry.venue_order_id,
        filled=entry.filled,
        filled_notional=entry.notional,
    )


def is_reconnect(event: Event) -> bool:
    """A feed's or broker's marker that its websocket reconnected (the adapters' ``LogEvent``)."""
    return type(event) is LogEvent and (
        event.data.get("state") == "reconnected"  # type: ignore[attr-defined]
        or "reconnected" in event.message.lower()  # type: ignore[attr-defined]
    )


class Venue(Protocol):
    name: str

    def connect(self, sink: Sink, clock: Clock, accounting: Accounting) -> None: ...

    async def start(self) -> None: ...

    async def stop(self) -> None: ...

    def submit(self, request: OrderRequest) -> None: ...

    def cancel(self, client_order_id: str) -> None: ...

    def on_market_events(self, events: Sequence[Event]) -> None:
        """Market data the runtime is about to deliver (simulators match against it)."""
        ...


class BrokerVenue:
    """Adapter from the synchronous :class:`Venue` interface to an async ``Broker``."""

    def __init__(
        self,
        broker: Broker | None = None,
        *,
        name: str = "broker",
        on_failure: Callable[[str], None] | None = None,
        on_reconnect: Callable[[], None] | None = None,
        on_unresolved: Callable[[], None] | None = None,
        unknown_outcome_delays: Sequence[float] = UNKNOWN_OUTCOME_DELAYS,
        journal: OrderJournal | None = None,
    ) -> None:
        self.name = name
        self._broker = broker
        self._on_failure = on_failure
        self._on_reconnect = on_reconnect
        self._on_unresolved = on_unresolved
        self._delays = tuple(unknown_outcome_delays)
        self._stopping = False
        # Start tracking before the HTTP await: the stream may answer before a timeout.
        self._pending: dict[str, OrderRequest] = {}
        # Pending sends whose outcome is ambiguous: they hold new exposure on their instrument.
        self._ambiguous: set[str] = set()
        self._refused: dict[str, None] = {}  # recent definite refusals, oldest first
        # recent refusals made here, never sent, oldest first: client id -> held_back() answer
        self._withheld: dict[str, int] = {}
        self._held_in_a_row = 0  # orders held back here since the broker last took one
        self._cancel_failures: dict[str, int] = {}  # failed cancels in a row per order, bounded
        self._contradicted: dict[str, None] = {}  # refusals the venue contradicted, oldest first
        #: Execution reports without a trade id: never booked (newest last, bounded).
        self.quarantined: deque[FillEvent] = deque(maxlen=_REMEMBERED)
        self._holds: dict[str, str] = {}  # instrument -> why only reduce-only orders may go
        self._hold_checks: dict[str, int] = {}  # instrument -> agreeing snapshots in a row
        self.journal: OrderJournal | None = None
        self._restored: list[OrderRequest] = []
        self._recheck = False
        self._sink: Sink | None = None
        self._clock: Clock | None = None
        self._pump_task: asyncio.Task[None] | None = None
        self._tasks: set[asyncio.Task[None]] = set()
        self._submits: set[asyncio.Task[None]] = set()
        # Checked immediately before an order is handed to the broker: a reason refuses it.  The
        # node installs the kill switch here, so an order created before a kill never goes out
        # after it.
        self.gate: Callable[[OrderRequest], str | None] | None = None
        self._resolving: set[asyncio.Task[None]] = set()
        self._given_up: set[str] = set()  # pending sends whose status queries gave up
        if journal is not None:
            self.use_journal(journal)

    @property
    def broker(self) -> Broker:
        if self._broker is None:
            raise RuntimeError("no broker bound to this venue")
        return self._broker

    @property
    def bound_broker(self) -> Broker | None:
        return self._broker

    async def open_orders_snapshot(self) -> list[OrderEvent] | None:
        """None means no listing capability, not evidence that the account has no orders."""
        lister: Callable[[], Awaitable[Sequence[OrderEvent]]] | None = getattr(
            self.broker, "open_orders", None
        )
        return list(await lister()) if callable(lister) else None

    def bind(self, broker: Broker) -> None:
        """Attach the broker (the node builds it lazily so configs load offline)."""
        self._broker = broker

    def connect(self, sink: Sink, clock: Clock, accounting: Accounting) -> None:
        self._sink = sink
        self._clock = clock

    def use_journal(self, journal: OrderJournal) -> tuple[str, ...]:
        """Make ``journal`` the durable record of this venue's sends and take back the sends a
        previous run left unresolved: they stay pending (never sent again) and are queried and
        reconciled once the venue starts.  Returns their client order ids."""
        if self.journal is not None:
            raise RuntimeError(f"venue {self.name!r} already has an order journal")
        self.journal = journal
        for entry in journal.unresolved():
            request = entry.request()
            self._pending[request.client_order_id] = request
            self._ambiguous.add(request.client_order_id)
            self._restored.append(request)
        for instrument, held in journal.holds().items():
            self._holds[instrument] = held.reason
            self._hold_checks[instrument] = 0
        self._recheck = bool(self._holds) or any(o.status != DONE for o in journal.orders())
        return tuple(r.client_order_id for r in self._restored)

    async def start(self) -> None:
        if self.journal is not None:
            self.journal.start()  # locked and checkpointed before anything can be sent
            restore = getattr(self.broker, "restore_orders", None)
            if callable(restore):
                live = [_restored(o) for o in self.journal.orders() if o.status != DONE]
                if live:
                    restore(live)  # before connect: the first reports already name them
        await self.broker.connect()
        self._pump_task = asyncio.create_task(self._pump(), name=f"{self.name}-events")
        restored, self._restored = self._restored, []
        if restored:
            now = self._now()
            self._emit(
                LogEvent(
                    ts_event=now,
                    ts_init=now,
                    level="warning",
                    message=(
                        f"{len(restored)} send(s) of a previous run are unresolved "
                        f"({', '.join(r.client_order_id for r in restored)}): never resent; "
                        "only reduce-only orders on their instruments until the broker confirms "
                        "or refuses them"
                    ),
                    source=self.name,
                    data={"state": "submit_unresolved_restored"},
                )
            )
            for request in restored:
                self._query(request)
        if self._holds:
            now = self._now()
            self._emit(
                LogEvent(
                    ts_event=now,
                    ts_init=now,
                    level="warning",
                    message=(
                        f"on hold since a previous run: {', '.join(sorted(self._holds))}; only "
                        "reduce-only orders until broker position snapshots confirm the ledger "
                        "or the hold is resolved offline"
                    ),
                    source=self.name,
                    data={"state": "hold_restored"},
                )
            )
        if self._recheck:
            self._recheck = False
            if self._on_unresolved is not None:
                self._on_unresolved()

    async def stop(self) -> None:
        self._stopping = True
        try:
            if self._tasks:
                await asyncio.gather(*list(self._tasks), return_exceptions=True)
            resolving = tuple(self._resolving)
            for task in resolving:
                task.cancel()
            if resolving:
                await asyncio.gather(*resolving, return_exceptions=True)
            if self._pump_task is not None:
                self._pump_task.cancel()
                await asyncio.gather(self._pump_task, return_exceptions=True)
                self._pump_task = None
            if self._broker is not None:
                await self._broker.close()
        finally:
            if self.journal is not None:
                self.journal.close()

    def on_market_events(self, events: Sequence[Event]) -> None:
        return None

    def submit(self, request: OrderRequest) -> None:
        task = self._spawn(self._submit(request))
        self._submits.add(task)
        task.add_done_callback(self._submits.discard)

    @property
    def in_flight(self) -> int:
        """Submits created but not finished (queued or inside ``broker.submit``)."""
        return len(self._submits)

    async def settle(self, timeout: float) -> int:  # noqa: ASYNC109 - a deadline argument
        """Wait up to ``timeout`` seconds for the submits in flight now to finish; returns how
        many there were.  What a kill switch needs before it cancels a second time."""
        pending = set(self._submits)
        if pending:
            await asyncio.wait(pending, timeout=timeout)
        return len(pending)

    @property
    def unknown_outcome(self) -> frozenset[str]:
        """Client ids still in transit or awaiting evidence after an ambiguous send."""
        return frozenset(self._pending)

    @property
    def unresolved(self) -> frozenset[str]:
        """The part of :attr:`unknown_outcome` whose status queries ended without an answer
        (or whose broker cannot report an order's status): only a late report or the operator
        resolves them now."""
        return frozenset(self._given_up)

    def confirm_open_orders(self, orders: Sequence[OrderEvent]) -> None:
        """A matching broker snapshot can acknowledge an order; absence proves nothing."""
        if self._pending:
            for event in orders:
                if not event.state.is_terminal and self._confirm(event):
                    self._emit(event)

    def _confirm(self, event: OrderEvent | FillEvent) -> bool:
        request = self._pending.get(event.client_order_id)
        if request is None or request.instrument != event.instrument or request.side != event.side:
            return False
        if isinstance(event, OrderEvent) and event.state is OrderState.SUBMITTED:
            return False
        del self._pending[event.client_order_id]
        self._ambiguous.discard(event.client_order_id)
        self._given_up.discard(event.client_order_id)
        if self.journal is not None:
            self.journal.sent(event.client_order_id)  # the venue has it
        return True

    @property
    def holds(self) -> dict[str, str]:
        """Instruments on hold (only reduce-only orders go out), with why."""
        return dict(self._holds)

    def confirm_hold(self, instrument: str, agrees: bool) -> bool:
        """One broker position snapshot of ``instrument``: ``agrees`` when it lists the
        instrument and its quantity matches the ledger.  Anything else starts the count again:
        a disagreeing snapshot, one without the instrument or without positions, and a pass
        that could not read the broker at all (``agrees`` false).  :data:`HOLD_CONFIRMATIONS`
        agreeing ones in a row end the hold; the count is not journaled, so a restart starts it
        again.  Returns whether the hold ended."""
        if instrument not in self._holds:
            return False
        if not agrees:
            self._hold_checks[instrument] = 0
            return False
        seen = self._hold_checks.get(instrument, 0) + 1
        if seen < HOLD_CONFIRMATIONS:
            self._hold_checks[instrument] = seen
            return False
        del self._holds[instrument]
        self._hold_checks.pop(instrument, None)
        reason = f"{seen} broker position snapshots in a row agree with the ledger"
        if self.journal is not None:
            self.journal.release(instrument, reason)
        now = self._now()
        self._emit(
            LogEvent(
                ts_event=now,
                ts_init=now,
                level="warning",
                message=f"hold on {instrument} released: {reason}",
                source=self.name,
                data={"instrument": instrument, "state": "hold_released"},
            )
        )
        return True

    def _hold(self, instrument: str, reason: str, client_order_id: str) -> None:
        """Only reduce-only orders on ``instrument`` until the broker's positions confirm the
        ledger; a snapshot is requested."""
        self._holds[instrument] = reason
        self._hold_checks[instrument] = 0
        if self.journal is not None:
            self.journal.hold(instrument, reason, client_order_id, self._now())
        if not self._stopping and self._on_unresolved is not None:
            self._on_unresolved()

    def _exposure_hold(self, request: OrderRequest) -> str | None:
        """Why ``request`` must wait: its instrument is on hold, or an ambiguous send on it may
        already be working at the venue, so only an order that can only reduce the position
        may go.  A reduce-only tag counts only on a broker that enforces it
        (``ProviderInfo.reduce_only``); elsewhere the order is held like any other."""
        if is_reduce_only(request) and getattr(self.broker.info, "reduce_only", False):
            return None
        held = self._holds.get(request.instrument)
        if held is not None:
            return (
                f"{request.instrument} is on hold ({held}): only reduce-only orders until broker "
                "position snapshots confirm the ledger or the hold is resolved offline"
            )
        for cid in self._ambiguous:
            sent = self._pending.get(cid)
            if sent is not None and sent.instrument == request.instrument:
                return (
                    f"the send of {cid} on {request.instrument} is unresolved: only reduce-only "
                    "orders until the broker confirms or refuses it (check the broker; do not "
                    "resend)"
                )
        return None

    def cancel(self, client_order_id: str) -> None:
        self._spawn(self._cancel(client_order_id))

    @property
    def supports_modify(self) -> bool:
        """Whether the bound broker offers the optional ``async modify(client_order_id, *,
        price, quantity, trigger_price)`` amendment capability."""
        return callable(getattr(self._broker, "modify", None))

    @property
    def supports_link(self) -> bool:
        """Whether the bound broker offers the optional ``async link_orders(kind,
        client_order_ids, group_id)`` (OCO / OUO) capability."""
        return callable(getattr(self._broker, "link_orders", None))

    def modify(
        self,
        client_order_id: str,
        *,
        price: Decimal | None = None,
        quantity: Decimal | None = None,
        trigger_price: Decimal | None = None,
    ) -> None:
        """Amend an open order through the broker's ``modify``; raises ``NotImplementedError``
        when the broker has no such capability (cancel and resubmit instead)."""
        if not self.supports_modify:
            raise NotImplementedError(f"broker {self.name!r} does not support amendments")
        self._spawn(
            self._call(
                "modify",
                client_order_id,
                self.broker.modify(  # type: ignore[attr-defined]
                    client_order_id,
                    price=price,
                    quantity=quantity,
                    trigger_price=trigger_price,
                ),
            )
        )

    def link(self, kind: ContingencyKind, client_order_ids: Sequence[str], group_id: str) -> None:
        """Make open orders an OCO / OUO group through the broker's ``link_orders``; raises
        ``NotImplementedError`` when the broker has no such capability."""
        if not self.supports_link:
            raise NotImplementedError(f"broker {self.name!r} does not support contingent orders")
        self._spawn(
            self._call(
                "link",
                group_id,
                self.broker.link_orders(kind, list(client_order_ids), group_id),  # type: ignore[attr-defined]
            )
        )

    async def _call(self, what: str, ref: str, call: Awaitable[object]) -> None:
        try:
            await call
        except Exception as exc:
            now = self._now()
            self._emit(
                LogEvent(
                    ts_event=now,
                    ts_init=now,
                    level="error",
                    message=f"broker {what} failed: {type(exc).__name__}: {exc}",
                    source=self.name,
                    data={"ref": ref},
                )
            )

    def _spawn(self, coro) -> asyncio.Task[None]:  # type: ignore[no-untyped-def]
        task = asyncio.get_running_loop().create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    def _now(self) -> int:
        assert self._clock is not None
        return self._clock.now_ns

    def _emit(self, event: Event) -> None:
        assert self._sink is not None
        self._sink(event)

    async def _submit(self, request: OrderRequest) -> None:
        cid = request.client_order_id
        try:
            blocked = None if self.gate is None else self.gate(request)
        except Exception as exc:
            # No request has left the process if its pre-send gate fails.
            blocked = f"submit gate failed: {type(exc).__name__}: {exc}"
        held = blocked is None  # past the gate (the kill switch, a shutdown): a hold counts
        if blocked is None:
            blocked = self._exposure_hold(request)
        journal = self.journal
        if blocked is None and journal is not None:
            try:
                journal.submit(request, self._now())  # durable before anything leaves
            except JournalError as exc:
                blocked = f"not sent: {exc}"
        if blocked is not None:
            if held:
                self._held_in_a_row += 1
            self._withheld[cid] = self._held_in_a_row if held else 0
            if len(self._withheld) > _REMEMBERED:
                del self._withheld[next(iter(self._withheld))]
            self._emit(self._rejected(request, blocked))
            return
        self._pending[cid] = request
        try:
            await self.broker.submit(request)
        except (UnknownOutcome, TransportError, TimeoutError, ConnectionError) as exc:
            if cid in self._pending:
                self._unknown_outcome(request, exc)
        except Exception as exc:
            if self._pending.pop(cid, None) is not None:
                _remember(self._refused, cid)
                self._emit(
                    self._rejected(request, f"broker submit failed: {type(exc).__name__}: {exc}")
                )
        else:
            self._held_in_a_row = 0  # the broker took an order
            self._pending.pop(cid, None)
            if journal is not None:
                journal.sent(cid)

    def held_back(self, client_order_id: str) -> int | None:
        """``None`` unless this venue refused ``client_order_id`` itself, without handing it to
        the broker.  For a hold (an exposure hold, an order journal that cannot be written): how
        many orders in a row, this one included, the venue had held back since the broker last
        took one.  ``0`` for a refusal of the pre-send gate (the kill switch, a shutdown), which
        says nothing about the way to the broker.  The record keeps the most recent refusals."""
        return self._withheld.get(client_order_id)

    def _rejected(self, request: OrderRequest, reason: str) -> OrderEvent:
        now = self._now()
        return OrderEvent(
            ts_event=now,
            ts_init=now,
            client_order_id=request.client_order_id,
            instrument=request.instrument,
            state=OrderState.REJECTED,
            side=request.side,
            quantity=request.quantity,
            order_type=request.order_type,
            price=request.price,
            reason=reason,
        )

    def _unknown_outcome(self, request: OrderRequest, exc: Exception) -> None:
        """The send may have reached the venue: keep the order SUBMITTED and find out."""
        cid = request.client_order_id
        self._ambiguous.add(cid)
        if self.journal is not None:
            self.journal.lost(cid, f"{type(exc).__name__}: {exc}")
        now = self._now()
        self._emit(
            LogEvent(
                ts_event=now,
                ts_init=now,
                level="warning",
                message=f"submit of {cid} has an unknown outcome, checking the venue: {exc}",
                source=self.name,
                data={"client_order_id": cid, "state": "submit_unknown"},
            )
        )
        if self._stopping:
            self._log_unresolved(cid, "venue is stopping")
            return
        self._query(request)

    def _query(self, request: OrderRequest) -> None:
        task = asyncio.get_running_loop().create_task(self._resolve(request))
        self._resolving.add(task)
        task.add_done_callback(self._resolving.discard)

    async def _resolve(self, request: OrderRequest) -> None:
        """Poll for a matching report, leaving inconclusive sends open for late reports."""
        cid = request.client_order_id
        status = getattr(self.broker, "order_status", None)
        if status is None:
            self._log_unresolved(cid, "the broker cannot report an order's status")
            return
        failure = "no answer"
        for delay in self._delays:
            await asyncio.sleep(delay)
            if cid not in self._pending:
                return
            try:
                event = await status(request)
            except Exception as exc:
                failure = f"{type(exc).__name__}: {exc}"
                continue
            if cid not in self._pending:
                return
            if event is not None and event.client_order_id == cid and self._confirm(event):
                self._emit(event)
                return
            failure = "no matching venue confirmation"
        self._log_unresolved(cid, failure)

    def _log_unresolved(self, cid: str, why: str) -> None:
        if cid not in self._pending:
            return
        self._given_up.add(cid)
        now = self._now()
        self._emit(
            LogEvent(
                ts_event=now,
                ts_init=now,
                level="error",
                message=f"submit of {cid} stays unresolved: {why}; check with broker, do not retry",
                source=self.name,
                data={"client_order_id": cid, "state": "submit_unresolved"},
            )
        )
        if not self._stopping and self._on_unresolved is not None:
            self._on_unresolved()

    async def _cancel(self, client_order_id: str) -> None:
        """Cancel through the broker.  A failure is logged as an ``error``; when the cancels of
        one order keep failing (a killed node resends them), the 1st, 2nd, 4th, 8th... failure
        is logged, with the count."""
        failures = self._cancel_failures
        try:
            await self.broker.cancel(client_order_id)
        except Exception as exc:
            count = failures.pop(client_order_id, 0) + 1
            failures[client_order_id] = count
            if len(failures) > _REMEMBERED:
                del failures[next(iter(failures))]
            if count & (count - 1):
                return
            now = self._now()
            again = "" if count == 1 else f" (failure {count} for this order)"
            self._emit(
                LogEvent(
                    ts_event=now,
                    ts_init=now,
                    level="error",
                    message=f"broker cancel failed: {type(exc).__name__}: {exc}{again}",
                    source=self.name,
                    data={"client_order_id": client_order_id},
                )
            )
        else:
            failures.pop(client_order_id, None)

    async def _pump(self) -> None:
        try:
            async for event in self.broker.events():
                kind = type(event)
                if kind is FillEvent and not event.trade_id:  # type: ignore[attr-defined]
                    self._quarantine(event)  # type: ignore[arg-type]
                    continue
                if kind is OrderEvent or kind is FillEvent:
                    if self._pending:
                        self._confirm(event)  # type: ignore[arg-type]
                    if self._refused or self.journal is not None:
                        self._contradicts(event)  # type: ignore[arg-type]
                    if kind is OrderEvent and self.journal is not None:
                        self._journal_venue_id(event)  # type: ignore[arg-type]
                self._emit(event)
                if self._on_reconnect is not None and is_reconnect(event):
                    self._on_reconnect()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._failed(f"broker event stream failed: {type(exc).__name__}: {exc}")
            return
        if not self._stopping:  # the stream ended on its own: no report can reach us any more
            self._failed("broker event stream ended")

    def _journal_venue_id(self, event: OrderEvent) -> None:
        """A ``SUBMITTED`` report with the venue's order id (a placement reply names the order):
        the OMS records no state for it, so the journal gets the id here, before the runtime
        sees the report."""
        if event.state is OrderState.SUBMITTED and event.venue_order_id:
            assert self.journal is not None
            self.journal.sent(event.client_order_id, event.venue_order_id)

    def _quarantine(self, fill: FillEvent) -> None:
        """An execution report without a trade id: a repeat could not be told from a second
        fill, so it is not booked; the instrument goes on hold until the venue's positions
        decide (a snapshot is requested)."""
        self.quarantined.append(fill)
        reason = "execution report without a trade id"
        if self.journal is not None:
            self.journal.quarantine(fill, reason)
        now = self._now()
        self._emit(
            LogEvent(
                ts_event=now,
                ts_init=now,
                level="error",
                message=(
                    f"{reason} for {fill.client_order_id or '?'} ({fill.side.value} "
                    f"{fill.quantity} {fill.instrument} @ {fill.price}) is quarantined, not "
                    f"booked: {fill.instrument} is on hold; reconcile positions with the broker"
                ),
                source=self.name,
                data={"client_order_id": fill.client_order_id, "state": "fill_quarantined"},
            )
        )
        self._hold(fill.instrument, reason, fill.client_order_id)

    def _contradicts(self, event: OrderEvent | FillEvent) -> None:
        """A venue report for an order whose send was refused outright (this run, or a refusal
        the journal holds): the venue has it after all.  The report is applied and the
        instrument goes on hold; a snapshot is requested."""
        cid = event.client_order_id
        if type(event) is OrderEvent and event.state is OrderState.REJECTED:
            return
        if cid in self._refused:  # refused by the broker in this run
            del self._refused[cid]
        elif cid in self._contradicted or not self._refused_before(cid):
            return
        _remember(self._contradicted, cid)
        now = self._now()
        self._emit(
            LogEvent(
                ts_event=now,
                ts_init=now,
                level="error",
                message=(
                    f"the send of {cid} was refused but the venue reports it ({event.kind}): "
                    f"{event.instrument} is on hold; reconcile with the broker"
                ),
                source=self.name,
                data={"client_order_id": cid, "state": "refusal_contradicted"},
            )
        )
        self._hold(event.instrument, f"the venue reports {cid}, whose send was refused", cid)

    def _refused_before(self, cid: str) -> bool:
        """Whether the journal holds a refusal of ``cid`` before the venue ever accepted it."""
        entry = None if self.journal is None else self.journal.get(cid)
        return entry is not None and entry.state is OrderState.REJECTED and not entry.accepted

    def _failed(self, message: str) -> None:
        now = self._now()
        self._emit(
            LogEvent(ts_event=now, ts_init=now, level="error", message=message, source=self.name)
        )
        if self._on_failure is not None:
            self._on_failure(message)
