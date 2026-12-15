"""Record events to disk and read them back with :mod:`vietquant.runtime.replay`.

:class:`EventSink` is the one interface a storage backend implements (the lake's Parquet sink
does the same).  :class:`JsonlSink` writes ``event.to_dict()`` lines, one file per UTC day,
run, event kind and instrument::

    <dir>/2026-11-20/run-143015-a3f9/trade__BINANCE_BTCUSDT.jsonl    (``.jsonl.gz`` if compressed)
    <dir>/2026-11-20/run-143015-a3f9/quote__BINANCE_BTCUSDT.jsonl
    <dir>/2026-11-20/run-143015-a3f9/log.jsonl                       (no instrument)

The day is that of ``ts_init``.  Every sink instance writes into its own ``run-*`` folder, so a
restarted recorder never appends to a file that a crashed process left unterminated.  Inside a
run, files are appended to; the number of simultaneously open files is bounded (least recently
used are closed and reopened in append mode, which gzip supports as multi-member streams).
:meth:`JsonlSink.sync` ends every open gzip member and syncs the files to disk; the node calls it
every few seconds through :meth:`Recorder.tick`, so a crash loses seconds of data, not a whole
file.  Handles of a UTC day that has ended are closed when the first event of a later day
arrives.  :class:`Recorder` subscribes a sink to a bus for chosen event kinds.
"""

from __future__ import annotations

import gzip
import io
import json
import os
import re
import secrets
import time
from collections import OrderedDict
from collections.abc import Iterable
from pathlib import Path
from typing import IO, Protocol, runtime_checkable

from vietquant.core.domain import NS_PER_DAY, from_ns
from vietquant.runtime.bus import Bus, Subscription
from vietquant.runtime.events import EVENT_TYPES, MARKET_DATA, Event

SYNC_INTERVAL_S = 5.0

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


class _Out:
    """One output file.  A gzip file is written as members: :meth:`end_member` terminates the
    current one (trailer with CRC) and the next write starts a new member, so a crash never
    leaves more than the writes since the last sync unterminated."""

    __slots__ = ("day", "dirty", "gz", "raw", "text")

    def __init__(self, path: Path, day: int, compress: bool) -> None:
        self.day = day
        self.dirty = False
        self.gz: gzip.GzipFile | None = None
        self.text: IO[str] | None = None
        self.raw: IO[bytes] | None = None
        if compress:
            self.raw = path.open("ab")
        else:
            self.text = path.open("a", encoding="utf-8")

    def write(self, line: str) -> None:
        if self.text is None:
            assert self.raw is not None
            self.gz = gzip.GzipFile(fileobj=self.raw, mode="ab")
            self.text = io.TextIOWrapper(self.gz, encoding="utf-8", write_through=False)
        self.text.write(line)
        self.dirty = True

    def end_member(self) -> None:
        """Finish the current gzip member (plain files: flush) and push it to the disk."""
        if self.text is not None:
            self.text.flush()
            if self.raw is not None:
                self.text.close()  # writes the gzip trailer; the raw file stays open
                self.text = self.gz = None
        if self.dirty:
            if self.raw is not None:
                self.raw.flush()
                os.fsync(self.raw.fileno())
            elif self.text is not None:
                os.fsync(self.text.fileno())
            self.dirty = False

    def close(self) -> None:
        try:
            self.end_member()
        finally:
            if self.raw is not None:
                self.raw.close()
            elif self.text is not None:
                self.text.close()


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
        self._open: OrderedDict[Path, _Out] = OrderedDict()
        self._paths: dict[tuple[int, str, str | None], Path] = {}  # (UTC day, kind, instrument)
        self._latest_day = -1
        self._run = f"run-{time.strftime('%H%M%S', time.gmtime())}-{secrets.token_hex(2)}"
        self.written = 0

    def path_for(self, event: Event) -> Path:
        instrument = getattr(event, "instrument", None)
        key = (event.ts_init // NS_PER_DAY, event.kind, instrument)
        path = self._paths.get(key)
        if path is None:
            if len(self._paths) >= 4096:  # a long run: forget the past days' paths
                self._paths.clear()
            name = event.kind
            if instrument:
                name += "__" + instrument_tag(instrument)
            name += ".jsonl.gz" if self.compress else ".jsonl"
            day = from_ns(event.ts_init).date().isoformat()
            path = self._paths[key] = self.directory / day / self._run / name
        return path

    def _handle(self, path: Path, day_index: int) -> _Out:
        if day_index > self._latest_day:
            self._latest_day = day_index
            for old in [p for p, out in self._open.items() if out.day < day_index]:
                self._open.pop(old).close()  # a finished UTC day is never written again
        handle = self._open.get(path)
        if handle is not None:
            self._open.move_to_end(path)
            return handle
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = self._open[path] = _Out(path, day_index, self.compress)
        while len(self._open) > self._max_open:
            _, oldest = self._open.popitem(last=False)
            oldest.close()
        return handle

    def write(self, event: Event) -> None:
        line = json.dumps(event.to_dict(), separators=(",", ":"), allow_nan=False)
        self._handle(self.path_for(event), event.ts_init // NS_PER_DAY).write(line + "\n")
        self.written += 1

    def flush(self) -> None:
        for handle in self._open.values():
            if handle.text is not None:
                handle.text.flush()

    def sync(self) -> None:
        """End every open gzip member and ``fsync`` the files with unsynced writes."""
        for handle in self._open.values():
            handle.end_member()

    def close(self) -> None:
        try:
            for handle in self._open.values():
                handle.close()
        finally:
            self._open.clear()


class Recorder:
    """Write bus events of chosen ``kinds`` to a sink (default: market data)."""

    def __init__(
        self,
        sink: EventSink,
        kinds: Iterable[str] | None = None,
        *,
        flush_every: int = 10_000,
        sync_every_s: float = SYNC_INTERVAL_S,
    ) -> None:
        names = {cls.kind for cls in MARKET_DATA} if kinds is None else set(kinds)
        unknown = sorted(names - set(EVENT_TYPES))
        if unknown:
            raise ValueError(f"unknown event kinds {unknown}; choose from {sorted(EVENT_TYPES)}")
        self.sink = sink
        self.kinds = frozenset(names)
        self._types = tuple(EVENT_TYPES[k] for k in sorted(names))
        self._flush_every = flush_every
        self._sync_every_s = sync_every_s
        self._next_sync = time.monotonic() + sync_every_s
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

    def wants(self, event: Event) -> bool:
        """Whether this recorder writes ``event``'s kind."""
        return isinstance(event, self._types)

    def record(self, event: Event) -> None:
        """Write ``event`` if its kind is recorded, without the bus (for an event the node
        conflated away before it reached the bus)."""
        if self.wants(event):
            self._on_event(event)

    def _on_event(self, event: Event) -> None:
        self.sink.write(event)
        self.count += 1
        if self._flush_every and self.count % self._flush_every == 0:
            self.sink.flush()

    def tick(self, now: float | None = None) -> bool:
        """Make what was written so far durable when ``sync_every_s`` seconds have passed
        since the last time (monotonic clock; the node calls this from its supervisor loop).
        Sinks without a ``sync`` method are left alone.  Returns whether a sync ran."""
        now = time.monotonic() if now is None else now
        if now < self._next_sync:
            return False
        self._next_sync = now + self._sync_every_s
        sync = getattr(self.sink, "sync", None)
        if sync is None:
            return False
        sync()
        return True

    def close(self) -> None:
        self.detach()
        self.sink.flush()
        self.sink.close()
