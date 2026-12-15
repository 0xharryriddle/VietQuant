"""Clocks: simulated (event-driven, deterministic) and live (wall time on asyncio).

Both satisfy :class:`Clock`.  Timers deliver a :class:`~vietquant.runtime.events.TimerEvent`
to a callback; the runtime publishes it on the bus.

* :class:`SimClock` only moves when the runtime calls :meth:`SimClock.advance_to` with the
  timestamp of the next event.  Timers due at or before that timestamp fire first, in
  ``(fire time, creation order)`` order, each with ``now_ns`` set to its own fire time, so a
  run is fully deterministic.  A repeating timer with a tiny interval and a large time jump
  fires once per interval; keep intervals sensible for the data's granularity.
* :class:`LiveClock` reads ``time.time_ns()`` (never going backwards) and schedules timers on
  the asyncio loop; timers set before a loop exists start when :meth:`LiveClock.attach` runs.
"""

from __future__ import annotations

import asyncio
import heapq
import itertools
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from vietquant.runtime.events import TimerEvent

TimerCallback = Callable[[TimerEvent], None]


@dataclass(slots=True)
class _Timer:
    name: str
    callback: TimerCallback
    next_ns: int
    interval_ns: int | None
    stop_ns: int | None
    generation: int
    handle: asyncio.TimerHandle | None = None


def _check_timer(name: str, interval_ns: int | None, start_ns: int, stop_ns: int | None) -> None:
    if not name:
        raise ValueError("timer name must be nonempty")
    if interval_ns is not None and (not isinstance(interval_ns, int) or interval_ns <= 0):
        raise ValueError("timer interval_ns must be a positive integer")
    if stop_ns is not None and stop_ns < start_ns:
        raise ValueError("timer stop_ns must not precede its start")


class Clock:
    """Interface shared by the simulated and live clocks."""

    @property
    def now_ns(self) -> int:
        raise NotImplementedError

    def set_timer(
        self,
        name: str,
        interval_ns: int,
        callback: TimerCallback,
        *,
        start_ns: int | None = None,
        stop_ns: int | None = None,
    ) -> None:
        """Fire ``callback`` every ``interval_ns``, first at ``start_ns`` (default: now +
        interval), until ``stop_ns`` (inclusive) or cancellation.  Replaces a timer of the
        same name."""
        raise NotImplementedError

    def set_alarm(self, name: str, at_ns: int, callback: TimerCallback) -> None:
        """Fire ``callback`` once at ``at_ns``.  Replaces a timer of the same name."""
        raise NotImplementedError

    def cancel_timer(self, name: str) -> bool:
        raise NotImplementedError

    @property
    def timer_names(self) -> tuple[str, ...]:
        raise NotImplementedError


class SimClock(Clock):
    """Deterministic clock advanced by the runtime; starts at ``start_ns``."""

    def __init__(self, start_ns: int = 0) -> None:
        self._now = start_ns
        self._timers: dict[str, _Timer] = {}
        self._heap: list[tuple[int, int, str, int]] = []
        self._seq = itertools.count()
        self._generation = itertools.count()

    @property
    def now_ns(self) -> int:
        return self._now

    def set_time(self, ts_ns: int) -> None:
        """Jump to ``ts_ns`` without firing timers; only legal while no timer is armed."""
        if self._timers:
            raise RuntimeError("set_time is only allowed before timers are armed")
        self._now = ts_ns

    def set_timer(
        self,
        name: str,
        interval_ns: int,
        callback: TimerCallback,
        *,
        start_ns: int | None = None,
        stop_ns: int | None = None,
    ) -> None:
        first = self._now + interval_ns if start_ns is None else start_ns
        _check_timer(name, interval_ns, first, stop_ns)
        self._arm(_Timer(name, callback, first, interval_ns, stop_ns, next(self._generation)))

    def set_alarm(self, name: str, at_ns: int, callback: TimerCallback) -> None:
        _check_timer(name, None, at_ns, None)
        self._arm(_Timer(name, callback, at_ns, None, None, next(self._generation)))

    def _arm(self, timer: _Timer) -> None:
        self._timers[timer.name] = timer
        heapq.heappush(self._heap, (timer.next_ns, next(self._seq), timer.name, timer.generation))

    def cancel_timer(self, name: str) -> bool:
        return self._timers.pop(name, None) is not None

    @property
    def timer_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._timers))

    def next_timer_ns(self) -> int | None:
        """Fire time of the earliest armed timer, or ``None``."""
        while self._heap:
            when, _, name, generation = self._heap[0]
            timer = self._timers.get(name)
            if timer is not None and timer.generation == generation:
                return when
            heapq.heappop(self._heap)
        return None

    def advance_to(self, ts_ns: int) -> None:
        """Move time forward to ``ts_ns``, firing every timer due at or before it."""
        if ts_ns < self._now:
            raise ValueError(f"time cannot go backwards ({ts_ns} < {self._now})")
        heap = self._heap
        while heap and heap[0][0] <= ts_ns:
            when, _, name, generation = heapq.heappop(heap)
            timer = self._timers.get(name)
            if timer is None or timer.generation != generation:
                continue
            self._now = max(self._now, when)
            if timer.interval_ns is None:
                del self._timers[name]
            else:
                nxt = when + timer.interval_ns
                if timer.stop_ns is not None and nxt > timer.stop_ns:
                    del self._timers[name]
                else:
                    timer.next_ns = nxt
                    heapq.heappush(heap, (nxt, next(self._seq), name, generation))
            timer.callback(TimerEvent(ts_event=when, ts_init=when, name=name))
        self._now = ts_ns


_WALL_LOCK = threading.Lock()
_wall_last = 0


def wall_ns() -> int:
    """Wall-clock time in ns that never goes backwards within this process.

    ``time.time_ns()`` steps back when the system clock is corrected (NTP does this on a long
    run), and a recording stamped with it is no longer ordered by ``ts_init``, which replay
    refuses.  This holds the last value instead, so the stamps stay ordered and a step back
    shows as a short run of equal stamps.  Safe to call from several threads.
    """
    global _wall_last
    now = time.time_ns()
    with _WALL_LOCK:
        if now > _wall_last:
            _wall_last = now
        return _wall_last


class LiveClock(Clock):
    """Wall-clock time; timers run on the asyncio loop (never blocks, no threads)."""

    def __init__(self, loop: asyncio.AbstractEventLoop | None = None) -> None:
        self._loop = loop
        self._last = 0
        self._timers: dict[str, _Timer] = {}
        self._generation = itertools.count()

    @property
    def now_ns(self) -> int:
        self._last = max(self._last, time.time_ns())
        return self._last

    def attach(self, loop: asyncio.AbstractEventLoop | None = None) -> None:
        """Bind to a loop (default: the running one) and schedule timers set earlier."""
        self._loop = loop or asyncio.get_running_loop()
        for timer in list(self._timers.values()):
            if timer.handle is None:
                self._schedule(timer)

    def set_timer(
        self,
        name: str,
        interval_ns: int,
        callback: TimerCallback,
        *,
        start_ns: int | None = None,
        stop_ns: int | None = None,
    ) -> None:
        first = self.now_ns + interval_ns if start_ns is None else start_ns
        _check_timer(name, interval_ns, first, stop_ns)
        self._arm(_Timer(name, callback, first, interval_ns, stop_ns, next(self._generation)))

    def set_alarm(self, name: str, at_ns: int, callback: TimerCallback) -> None:
        _check_timer(name, None, at_ns, None)
        self._arm(_Timer(name, callback, at_ns, None, None, next(self._generation)))

    def _arm(self, timer: _Timer) -> None:
        self.cancel_timer(timer.name)
        self._timers[timer.name] = timer
        if self._loop is None:
            try:
                self._loop = asyncio.get_running_loop()
            except RuntimeError:
                return  # scheduled by attach()
        self._schedule(timer)

    def _schedule(self, timer: _Timer) -> None:
        assert self._loop is not None
        delay = max(0.0, (timer.next_ns - self.now_ns) / 1e9)
        timer.handle = self._loop.call_later(delay, self._fire, timer.name, timer.generation)

    def _fire(self, name: str, generation: int) -> None:
        timer = self._timers.get(name)
        if timer is None or timer.generation != generation:
            return
        when = timer.next_ns
        now = self.now_ns
        if timer.interval_ns is None:
            del self._timers[name]
        else:
            # after a stall the intervals that passed are skipped, not replayed in a burst: the
            # timer fires once now and its next fire is the next grid point in the future
            interval = timer.interval_ns
            nxt = when + interval * ((max(now - when, 0)) // interval + 1)
            if timer.stop_ns is not None and nxt > timer.stop_ns:
                del self._timers[name]
            else:
                timer.next_ns = nxt
                self._schedule(timer)
        timer.callback(TimerEvent(ts_event=when, ts_init=now, name=name))

    def cancel_timer(self, name: str) -> bool:
        timer = self._timers.pop(name, None)
        if timer is None:
            return False
        if timer.handle is not None:
            timer.handle.cancel()
        return True

    @property
    def timer_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._timers))
