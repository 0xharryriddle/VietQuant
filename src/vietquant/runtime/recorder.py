"""Record events to disk and read them back with :mod:`vietquant.runtime.replay`.

:class:`EventSink` is the one interface a storage backend implements (the lake's Parquet sink
does the same).  :class:`JsonlSink` writes ``event.to_dict()`` lines, one file per UTC day,
event kind and instrument::

    <dir>/2026-11-20/trade__BINANCE_BTCUSDT.jsonl        (``.jsonl.gz`` with compress=True)
    <dir>/2026-11-20/quote__BINANCE_BTCUSDT.jsonl
    <dir>/2026-11-20/log.jsonl                           (events without an instrument)

The day is that of ``ts_init``.  Files are appended to, so a restarted recorder continues the
day's files; the number of simultaneously open files is bounded (least recently used are
closed and reopened in append mode, which gzip supports as multi-member streams).
:class:`Recorder` subscribes a sink to a bus for chosen event kinds.
"""

from __future__ import annotations

import gzip
import json
import re
from collections import OrderedDict
from collections.abc import Iterable
from pathlib import Path
from typing import IO, Protocol, runtime_checkable

from vietquant.core.domain import NS_PER_DAY, from_ns
from vietquant.runtime.bus import Bus, Subscription
from vietquant.runtime.events import EVENT_TYPES, MARKET_DATA, Event

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]")


def instrument_tag(instrument: str) -> str:
    """The part of a recorder file name after ``<kind>__`` for ``instrument``
    (``BINANCE:BTCUSDT`` -> ``BINANCE_BTCUSDT``)."""
    return _UNSAFE.sub("-", instrument.replace(":", "_"))


@runtime_checkable
class EventSink(Protocol):
    def write(self, event: Event) -> None: ...

    def flush(self) -> None: ...

    def close(self) -> None: ...


class MemorySink:
    """Keeps events in a list (tests, notebooks)."""

    def __init__(self) -> None:
        self.events: list[Event] = []

    def write(self, event: Event) -> None:
        self.events.append(event)

    def flush(self) -> None:
        return None

    def close(self) -> None:
        return None


class JsonlSink:
    """Append-only JSONL files, see the module docstring for the layout."""

    def __init__(
        self, directory: str | Path, *, compress: bool = False, max_open_files: int = 64
    ) -> None:
        if max_open_files < 1:
            raise ValueError("max_open_files must be positive")
        self.directory = Path(directory)
        self.compress = compress
        self._max_open = max_open_files
        self._open: OrderedDict[Path, IO[str]] = OrderedDict()
        self._days: dict[int, str] = {}
        self.written = 0

    def path_for(self, event: Event) -> Path:
        day_index = event.ts_init // NS_PER_DAY
        day = self._days.get(day_index)
        if day is None:
            day = self._days[day_index] = from_ns(event.ts_init).date().isoformat()
        name = event.kind
        instrument = getattr(event, "instrument", None)
        if instrument:
            name += "__" + instrument_tag(instrument)
        return self.directory / day / (name + (".jsonl.gz" if self.compress else ".jsonl"))

    def _handle(self, path: Path) -> IO[str]:
        handle = self._open.get(path)
        if handle is not None:
            self._open.move_to_end(path)
            return handle
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.compress:
            handle = gzip.open(path, "at", encoding="utf-8")  # type: ignore[assignment]
        else:
            handle = path.open("a", encoding="utf-8")
        self._open[path] = handle  # type: ignore[assignment]
        while len(self._open) > self._max_open:
            _, oldest = self._open.popitem(last=False)
            oldest.close()
        return handle  # type: ignore[return-value]

    def write(self, event: Event) -> None:
        line = json.dumps(event.to_dict(), separators=(",", ":"), allow_nan=False)
        self._handle(self.path_for(event)).write(line + "\n")
        self.written += 1

    def flush(self) -> None:
        for handle in self._open.values():
            handle.flush()

    def close(self) -> None:
        for handle in self._open.values():
            handle.close()
        self._open.clear()


class Recorder:
    """Write bus events of chosen ``kinds`` to a sink (default: market data)."""

    def __init__(
        self, sink: EventSink, kinds: Iterable[str] | None = None, *, flush_every: int = 10_000
    ) -> None:
        names = {cls.kind for cls in MARKET_DATA} if kinds is None else set(kinds)
        unknown = sorted(names - set(EVENT_TYPES))
        if unknown:
            raise ValueError(f"unknown event kinds {unknown}; choose from {sorted(EVENT_TYPES)}")
        self.sink = sink
        self.kinds = frozenset(names)
        self._types = tuple(EVENT_TYPES[k] for k in sorted(names))
        self._flush_every = flush_every
        self._subscription: Subscription | None = None
        self._bus: Bus | None = None
        self.count = 0

    def attach(self, bus: Bus) -> None:
        if self._subscription is not None:
            raise RuntimeError("recorder is already attached")
        self._bus = bus
        # Last in line: the recorder sees events after every strategy handler ran.
        self._subscription = bus.subscribe(self._types, self._on_event, priority=1_000_000)

    def detach(self) -> None:
        if self._subscription is not None and self._bus is not None:
            self._bus.unsubscribe(self._subscription)
        self._subscription = None

    def _on_event(self, event: Event) -> None:
        self.sink.write(event)
        self.count += 1
        if self._flush_every and self.count % self._flush_every == 0:
            self.sink.flush()

    def close(self) -> None:
        self.detach()
        self.sink.flush()
        self.sink.close()
