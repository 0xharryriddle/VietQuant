"""In-process publish/subscribe by event type and instrument.

* Handlers are synchronous callables.  For one event they run in a fixed order: ascending
  ``priority``, then subscription order, whichever route (type, instrument or wildcard) they
  were registered through.  The same input therefore always gives the same call sequence.
* An event published from inside a handler is queued and delivered after the current event has
  reached all its handlers (FIFO), so dispatch never recurses and order stays well defined.
* Subscribing to :class:`~vietquant.runtime.events.Event` receives every event type.
* A handler exception propagates to the publisher unless ``on_error`` is given; with
  ``on_error`` the bus calls it and keeps delivering.
* One publish delivers at most ``max_cascade`` events (itself and those its handlers publish,
  directly or not); past that it raises ``RuntimeError`` naming the event that started it.  A
  handler that keeps reacting to what it causes (a strategy re-sending an order that a venue with
  no latency rejects at once) then stops the run instead of spinning forever.

:class:`AsyncBridge` connects the bus to asyncio for live use: pump an async event source into
the bus, publish from other threads, or consume bus events through an ``asyncio.Queue``.
"""

from __future__ import annotations

import asyncio
import itertools
from collections import deque
from collections.abc import AsyncIterator, Callable, Iterable
from dataclasses import dataclass
from typing import Any

from vietquant.runtime.events import Event

Handler = Callable[[Any], None]  # called with the event types it is subscribed to
ErrorHandler = Callable[[Exception, "Subscription", Event], None]


@dataclass(slots=True, eq=False)
class Subscription:
    handler: Handler
    types: tuple[type[Event], ...]
    instrument: str | None
    priority: int
    seq: int
    active: bool = True


class Bus:
    """Synchronous, deterministic event bus."""

    max_cascade = 1_000_000

    def __init__(self, on_error: ErrorHandler | None = None) -> None:
        self._on_error = on_error
        self._routes: dict[tuple[type[Event], str | None], list[Subscription]] = {}
        self._resolved: dict[tuple[type[Event], str | None], tuple[Subscription, ...]] = {}
        self._queue: deque[Event] = deque()
        self._dispatching = False
        self._seq = itertools.count()
        self.published = 0

    def subscribe(
        self,
        event_types: type[Event] | Iterable[type[Event]],
        handler: Handler,
        *,
        instrument: str | None = None,
        priority: int = 0,
    ) -> Subscription:
        """Register ``handler`` for ``event_types`` (optionally one instrument)."""
        types = (event_types,) if isinstance(event_types, type) else tuple(event_types)
        if not types or not all(isinstance(t, type) and issubclass(t, Event) for t in types):
            raise TypeError("event_types must be Event subclasses")
        sub = Subscription(handler, types, instrument, priority, next(self._seq))
        for t in types:
            self._routes.setdefault((t, instrument), []).append(sub)
        self._resolved.clear()
        return sub

    def unsubscribe(self, sub: Subscription) -> None:
        sub.active = False
        for t in sub.types:
            routes = self._routes.get((t, sub.instrument), [])
            if sub in routes:
                routes.remove(sub)
        self._resolved.clear()

    def publish(self, event: Event) -> None:
        """Deliver ``event`` now, or after the event being dispatched if called re-entrantly."""
        if self._dispatching:
            self._queue.append(event)
            return
        self._dispatching = True
        try:
            self._dispatch(event)
            queue = self._queue
            left = self.max_cascade
            while queue:
                left -= 1
                if left <= 0:
                    raise RuntimeError(
                        f"{self.max_cascade:,} events published while handling one {event.kind} "
                        f"event at {event.ts_init}: a handler keeps reacting to the events it "
                        "causes (for example a strategy that re-sends an order the venue rejects "
                        "at once, with no hold-off)"
                    )
                self._dispatch(queue.popleft())
        except BaseException:
            self._queue.clear()
            raise
        finally:
            self._dispatching = False

    def _dispatch(self, event: Event) -> None:
        self.published += 1
        key = (type(event), getattr(event, "instrument", None))
        subs = self._resolved.get(key)
        if subs is None:
            subs = self._resolve(*key)
            self._resolved[key] = subs
        on_error = self._on_error
        for sub in subs:
            if not sub.active:
                continue
            if on_error is None:
                sub.handler(event)
                continue
            try:
                sub.handler(event)
            except Exception as exc:
                on_error(exc, sub, event)

    def _resolve(self, cls: type[Event], instrument: str | None) -> tuple[Subscription, ...]:
        found: list[Subscription] = []
        for t in (cls, Event):
            found += self._routes.get((t, None), ())
            if instrument is not None:
                found += self._routes.get((t, instrument), ())
        return tuple(sorted(set(found), key=lambda s: (s.priority, s.seq)))

    def handlers_for(self, event_type: type[Event], instrument: str | None = None) -> int:
        """How many active handlers an event of this type and instrument reaches."""
        return len(self._resolve(event_type, instrument))


class EventQueue(asyncio.Queue[Event]):
    """``asyncio.Queue`` of events; when bounded and full the oldest event is dropped and
    counted in ``dropped`` (a slow consumer must not stall the trading loop)."""

    def __init__(self, maxsize: int = 0) -> None:
        super().__init__(maxsize)
        self.dropped = 0

    def offer(self, event: Event) -> None:
        if self.full():
            self.get_nowait()
            self.dropped += 1
        self.put_nowait(event)


class AsyncBridge:
    """Glue between :class:`Bus` and asyncio."""

    def __init__(self, bus: Bus, loop: asyncio.AbstractEventLoop | None = None) -> None:
        self.bus = bus
        self._loop = loop

    async def pump(self, source: AsyncIterator[Event]) -> int:
        """Publish every event of ``source`` on the bus; returns how many were published."""
        count = 0
        async for event in source:
            self.bus.publish(event)
            count += 1
        return count

    def publish_threadsafe(self, event: Event) -> None:
        """Publish from another thread; delivery happens on the bridge's loop."""
        loop = self._loop or asyncio.get_running_loop()
        loop.call_soon_threadsafe(self.bus.publish, event)

    def listen(
        self,
        *event_types: type[Event],
        instrument: str | None = None,
        maxsize: int = 0,
    ) -> EventQueue:
        """A queue receiving every matching bus event (all event types if none are named)."""
        queue = EventQueue(maxsize)
        self.bus.subscribe(event_types or (Event,), queue.offer, instrument=instrument)
        return queue
