"""Recorder sink that persists runtime events into the lake."""

from __future__ import annotations

from pathlib import Path

from vietquant.lake.store import Lake, LakeError
from vietquant.runtime.events import Event


class ParquetEventSink:
    """``EventSink`` (``write`` / ``flush`` / ``close``) backed by :meth:`Lake.write_events`.

    ``write`` buffers; the buffer is written when it reaches ``batch_size`` events and on
    ``flush()``/``close()``.  After ``flush()`` returns, every written event is on disk and
    visible to ``Lake.events`` and ``Lake.query``.  If a flush fails the buffer is kept (the
    lake de-duplicates exact repeats, so retrying is safe) and the error propagates.  Writing
    after ``close()`` raises.  Not thread-safe: call it from the loop that owns it.
    """

    def __init__(self, lake: Lake | str | Path | None = None, *, batch_size: int = 10_000) -> None:
        if batch_size < 1:
            raise LakeError("batch_size must be at least 1")
        self.lake = lake if isinstance(lake, Lake) else Lake(lake)
        self.batch_size = batch_size
        self._buffer: list[Event] = []
        self._closed = False
        self.flushed = 0

    @property
    def pending(self) -> int:
        """Events accepted but not yet on disk."""
        return len(self._buffer)

    def write(self, event: Event) -> None:
        if self._closed:
            raise LakeError("sink is closed")
        self._buffer.append(event)
        if len(self._buffer) >= self.batch_size:
            self.flush()

    def flush(self) -> None:
        if not self._buffer:
            return
        self.lake.write_events(self._buffer, batch_size=len(self._buffer))
        self.flushed += len(self._buffer)
        self._buffer = []

    def close(self) -> None:
        if self._closed:
            return
        self.flush()
        self._closed = True

    def __enter__(self) -> ParquetEventSink:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
