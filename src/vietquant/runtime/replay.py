"""Replay: turn stored data into one deterministic, time-ordered event stream.

:func:`merge_events` merges any number of event sources (iterables of events, JSONL files or
directories written by :class:`~vietquant.runtime.recorder.JsonlSink`) in ``ts_init`` order.
Ties break by source position, then by order within the source, so the merge is stable and
reproducible.  Every source must itself be sorted by ``ts_init``; a source that goes backwards
raises ``ValueError`` (replaying it would break causality).  A Parquet reader only has to be an
``Iterator[Event]`` to plug in.

:func:`bar_events` converts :class:`~vietquant.data.bars.MarketData` (or bars) into
``BarEvent``\\ s with ``ts_event == ts_init ==`` the bar's close time, the bar engine's clock.
"""

from __future__ import annotations

import gzip
import heapq
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import IO

from vietquant.core.domain import Bar
from vietquant.data.bars import MarketData
from vietquant.runtime.events import BarEvent, Event, event_from_dict, instrument_id

Source = Iterable[Event] | str | Path


def _open_text(path: Path) -> IO[str]:
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")  # type: ignore[return-value]
    return path.open("r", encoding="utf-8")


def read_jsonl(
    path: str | Path,
    *,
    kinds: Iterable[str] | None = None,
    instruments: Iterable[str] | None = None,
) -> Iterator[Event]:
    """Events from one JSONL(.gz) file, or from every ``*.jsonl[.gz]`` under a directory
    (merged by time).  Malformed lines raise ``ValueError`` naming file and line.

    ``kinds`` and ``instruments`` keep only those events; in a directory the recorder's file
    names (``<kind>__<VENUE>_<SYMBOL>.jsonl[.gz]``) pick the files, so a recording made with
    ``kinds: "all"`` is read for its market data without parsing (or sort-checking) the order,
    fill and log files, and a large file of another instrument is never opened."""
    target = Path(path)
    kind_set = None if kinds is None else frozenset(kinds)
    wanted = None if instruments is None else frozenset(instruments)
    if target.is_dir():
        files = sorted([*target.rglob("*.jsonl"), *target.rglob("*.jsonl.gz")])
        if kind_set is not None or wanted is not None:
            from vietquant.runtime.recorder import instrument_tag

            tags = None if wanted is None else {instrument_tag(i) for i in wanted}
            files = [f for f in files if _file_matches(f, kind_set, tags)]
        if not files:
            what = "".join(
                f" {label} {', '.join(sorted(values))}"
                for label, values in (("of", kind_set), ("for", wanted))
                if values is not None
            )
            raise ValueError(f"no .jsonl or .jsonl.gz files{what} under {target}")
        yield from merge_events(*files)
        return
    if not target.is_file():
        raise ValueError(f"replay source {target} does not exist")
    if kind_set is not None or wanted is not None:
        for event in read_jsonl(target):
            if (kind_set is None or event.kind in kind_set) and (
                wanted is None or getattr(event, "instrument", None) in wanted
            ):
                yield event
        return
    with _open_text(target) as handle:
        for number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield event_from_dict(json.loads(line))
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"{target}:{number}: {exc}") from None


def _file_matches(path: Path, kinds: frozenset[str] | None, tags: set[str] | None) -> bool:
    stem = path.name.removesuffix(".gz").removesuffix(".jsonl")
    kind, _, tag = stem.partition("__")
    return (kinds is None or kind in kinds) and (tags is None or tag in tags)


def _sorted(source: Iterable[Event], label: str) -> Iterator[Event]:
    last = None
    for event in source:
        if last is not None and event.ts_init < last:
            raise ValueError(
                f"replay source {label} is not sorted by ts_init ({event.ts_init} after {last})"
            )
        last = event.ts_init
        yield event


def merge_events(*sources: Source) -> Iterator[Event]:
    """Merge sources by ``ts_init`` with stable tie-breaking (see the module docstring)."""

    def tagged(index: int, source: Source) -> Iterator[tuple[int, int, int, Event]]:
        events = read_jsonl(source) if isinstance(source, str | Path) else source
        label = str(source) if isinstance(source, str | Path) else f"#{index}"
        for n, event in enumerate(_sorted(events, label)):
            yield event.ts_init, index, n, event

    for _, _, _, event in heapq.merge(*(tagged(i, s) for i, s in enumerate(sources))):
        yield event


def window(
    events: Iterable[Event], start_ns: int | None = None, end_ns: int | None = None
) -> Iterator[Event]:
    """Events with ``start_ns <= ts_init <= end_ns`` (either bound optional)."""
    for event in events:
        if start_ns is not None and event.ts_init < start_ns:
            continue
        if end_ns is not None and event.ts_init > end_ns:
            break
        yield event


def bar_events(
    data: MarketData | Iterable[Bar], *, venue: str = "SIM", interval: str = "1d"
) -> Iterator[BarEvent]:
    """``BarEvent``\\ s in time order (symbols sorted within a timestamp), instruments named
    ``VENUE:SYMBOL``."""
    if isinstance(data, MarketData):
        for ts in data.timeline:
            for symbol in data.symbols:
                bar = data.bar(symbol, ts)
                if bar is not None:
                    yield _bar_event(bar, venue, interval)
        return
    for bar in sorted(data, key=lambda b: (b.ts_ns, b.symbol)):
        yield _bar_event(bar, venue, interval)


def _bar_event(bar: Bar, venue: str, interval: str) -> BarEvent:
    return BarEvent(
        ts_event=bar.ts_ns,
        ts_init=bar.ts_ns,
        instrument=instrument_id(venue, bar.symbol),
        interval=interval,
        open=bar.open,
        high=bar.high,
        low=bar.low,
        close=bar.close,
        volume=bar.volume,
    )
