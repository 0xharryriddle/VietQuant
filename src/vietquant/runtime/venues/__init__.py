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
  and the broker's ``order_status`` is asked until the venue answers; only an order the venue
  does not know after the last attempt is rejected.  A broker whose event stream ends or fails
  before :meth:`BrokerVenue.stop` is a failure (``on_failure``), because no report would reach
  the runtime any more.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from decimal import Decimal
from typing import Protocol

from vietquant.adapters.base import Broker, OrderRequest, UnknownOutcome
from vietquant.core.domain import ContingencyKind
from vietquant.runtime.accounting import Accounting
from vietquant.runtime.clock import Clock
from vietquant.runtime.events import Event, LogEvent, OrderEvent, OrderState

Sink = Callable[[Event], None]

#: Seconds to wait before each ``order_status`` query after a submit of unknown outcome.  The
#: last one is after Binance's ``recvWindow`` (5 s), so a request that was still on its way has
#: been refused by then.
UNKNOWN_OUTCOME_DELAYS = (0.5, 1.0, 2.0, 4.0)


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
        unknown_outcome_delays: Sequence[float] = UNKNOWN_OUTCOME_DELAYS,
    ) -> None:
        self.name = name
        self._broker = broker
        self._on_failure = on_failure
        self._on_reconnect = on_reconnect
        self._delays = tuple(unknown_outcome_delays)
        self._stopping = False
        self._unknown: set[str] = set()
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

    @property
    def broker(self) -> Broker:
        if self._broker is None:
            raise RuntimeError("no broker bound to this venue")
        return self._broker

    @property
    def bound_broker(self) -> Broker | None:
        return self._broker

    def bind(self, broker: Broker) -> None:
        """Attach the broker (the node builds it lazily so configs load offline)."""
        self._broker = broker

    def connect(self, sink: Sink, clock: Clock, accounting: Accounting) -> None:
        self._sink = sink
        self._clock = clock

    async def start(self) -> None:
        await self.broker.connect()
        self._pump_task = asyncio.create_task(self._pump(), name=f"{self.name}-events")

    async def stop(self) -> None:
        self._stopping = True
        for task in list(self._resolving):
            task.cancel()
        if self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)
        if self._pump_task is not None:
            self._pump_task.cancel()
            await asyncio.gather(self._pump_task, return_exceptions=True)
            self._pump_task = None
        if self._broker is not None:
            await self._broker.close()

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
        """Client order ids whose submit outcome is still unknown (not yet resolved)."""
        return frozenset(self._unknown)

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
        try:
            blocked = None if self.gate is None else self.gate(request)
            if blocked is not None:
                now = self._now()
                self._emit(
                    OrderEvent(
                        ts_event=now,
                        ts_init=now,
                        client_order_id=request.client_order_id,
                        instrument=request.instrument,
                        state=OrderState.REJECTED,
                        side=request.side,
                        quantity=request.quantity,
                        order_type=request.order_type,
                        price=request.price,
                        reason=blocked,
                    )
                )
                return
            await self.broker.submit(request)
        except UnknownOutcome as exc:
            self._unknown_outcome(request, exc)
        except Exception as exc:
            self._emit(
                self._rejected(request, f"broker submit failed: {type(exc).__name__}: {exc}")
            )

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
        self._unknown.add(cid)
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
        task = asyncio.get_running_loop().create_task(self._resolve(request))
        self._resolving.add(task)
        task.add_done_callback(self._resolving.discard)

    async def _resolve(self, request: OrderRequest) -> None:
        """Ask the venue about an order of unknown outcome: a report goes to the runtime; an
        order the venue still does not know after the last attempt is rejected."""
        cid = request.client_order_id
        status = getattr(self.broker, "order_status", None)
        if status is None:
            self._log_unresolved(
                cid, "the broker cannot report an order's status; reconciliation will decide"
            )
            return
        last = len(self._delays) - 1
        failure = "no answer"
        for attempt, delay in enumerate(self._delays):
            await asyncio.sleep(delay)
            if cid not in self._unknown:
                return  # the user stream reported the order meanwhile
            try:
                event = await status(request)
            except Exception as exc:
                failure = f"{type(exc).__name__}: {exc}"
                continue
            if cid not in self._unknown:
                return
            if event is not None:
                self._unknown.discard(cid)
                self._emit(event)
                return
            failure = "the venue does not know the order"
            if attempt == last:
                self._unknown.discard(cid)
                self._emit(
                    self._rejected(
                        request,
                        f"submit outcome unknown and the venue has no such order ({failure})",
                    )
                )
                return
        self._log_unresolved(
            cid, f"the venue could not be asked ({failure}); reconciliation will decide"
        )

    def _log_unresolved(self, cid: str, why: str) -> None:
        self._unknown.discard(cid)  # no longer in flight: reconciliation applies its normal rules
        now = self._now()
        self._emit(
            LogEvent(
                ts_event=now,
                ts_init=now,
                level="error",
                message=f"submit of {cid} stays unresolved: {why}",
                source=self.name,
                data={"client_order_id": cid},
            )
        )

    async def _cancel(self, client_order_id: str) -> None:
        try:
            await self.broker.cancel(client_order_id)
        except Exception as exc:
            now = self._now()
            self._emit(
                LogEvent(
                    ts_event=now,
                    ts_init=now,
                    level="error",
                    message=f"broker cancel failed: {type(exc).__name__}: {exc}",
                    source=self.name,
                    data={"client_order_id": client_order_id},
                )
            )

    async def _pump(self) -> None:
        try:
            async for event in self.broker.events():
                if self._unknown:  # the stream reports the order: the outcome is known
                    self._unknown.discard(getattr(event, "client_order_id", ""))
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

    def _failed(self, message: str) -> None:
        now = self._now()
        self._emit(
            LogEvent(ts_event=now, ts_init=now, level="error", message=message, source=self.name)
        )
        if self._on_failure is not None:
            self._on_failure(message)
