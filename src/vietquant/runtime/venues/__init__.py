"""Venues: where the runtime sends orders.

A :class:`Venue` takes ``OrderRequest`` objects and reports their life cycle as
``OrderEvent`` / ``FillEvent`` (and optionally ``AccountEvent`` / ``PositionEvent``) through a
sink callable.  The runtime owns the sink; it applies every report to the OMS and ledger.

* :class:`~vietquant.runtime.venues.sim.SimulatedVenue`: matches against market data in
  backtests and replays.
* :class:`~vietquant.runtime.venues.paper.PaperVenue`: the same simulator on a live feed.
* :class:`BrokerVenue`: forwards to an :class:`~vietquant.adapters.base.Broker` and routes its
  events back.  Strategy code is synchronous, so submits and cancels are scheduled on the
  running asyncio loop; a failed send becomes a REJECTED order event (never a silent drop).
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from typing import Protocol

from vietquant.adapters.base import Broker, OrderRequest
from vietquant.runtime.accounting import Accounting
from vietquant.runtime.clock import Clock
from vietquant.runtime.events import Event, LogEvent, OrderEvent, OrderState

Sink = Callable[[Event], None]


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
    ) -> None:
        self.name = name
        self._broker = broker
        self._on_failure = on_failure
        self._sink: Sink | None = None
        self._clock: Clock | None = None
        self._pump_task: asyncio.Task[None] | None = None
        self._tasks: set[asyncio.Task[None]] = set()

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
        self._spawn(self._submit(request))

    def cancel(self, client_order_id: str) -> None:
        self._spawn(self._cancel(client_order_id))

    def _spawn(self, coro) -> None:  # type: ignore[no-untyped-def]
        task = asyncio.get_running_loop().create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def _now(self) -> int:
        assert self._clock is not None
        return self._clock.now_ns

    def _emit(self, event: Event) -> None:
        assert self._sink is not None
        self._sink(event)

    async def _submit(self, request: OrderRequest) -> None:
        try:
            await self.broker.submit(request)
        except Exception as exc:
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
                    reason=f"broker submit failed: {type(exc).__name__}: {exc}",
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
                self._emit(event)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            message = f"broker event stream failed: {type(exc).__name__}: {exc}"
            now = self._now()
            self._emit(
                LogEvent(
                    ts_event=now, ts_init=now, level="error", message=message, source=self.name
                )
            )
            if self._on_failure is not None:
                self._on_failure(message)
