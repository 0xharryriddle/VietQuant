"""Replay: turn stored data into one deterministic, time-ordered event stream.

:func:`merge_events` merges any number of event sources (iterables of events, JSONL files or
directories written by :class:`~vietquant.runtime.recorder.JsonlSink`) in ``ts_init`` order.
Ties break by source position, then by order within the source, so the merge is stable and
reproducible.  Every source must itself be sorted by ``ts_init``; a source that goes backwards
raises ``ValueError`` (replaying it would break causality).  A trade or fill whose
``(kind, instrument, trade_id)`` another source already supplied is dropped with a warning (two
recordings of one feed, one run folder given twice).  A Parquet reader only has to be an
``Iterator[Event]`` to plug in.

:func:`bar_events` converts :class:`~vietquant.data.bars.MarketData` (or bars) into
``BarEvent``\\ s with ``ts_event == ts_init ==`` the bar's close time, the bar engine's clock.
"""

from __future__ import annotations

import heapq
import json
import re
import warnings
import zlib
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import IO

from vietquant.core.domain import Bar
from vietquant.data.bars import MarketData
from vietquant.runtime.events import BarEvent, Event, event_from_dict, instrument_id

Source = Iterable[Event] | str | Path

_ID_MEMORY_NS = 3600 * 10**9  # how long merge_events remembers a trade id, at least

_MAGIC = b"\x1f\x8b\x08"
_CHUNK = 1 << 20
_OK = object()  # a gzip member ended cleanly
_BAD = object()  # damaged region: the lines around it cannot be trusted


def _find_magic(handle: IO[bytes], offset: int) -> tuple[int | None, bool]:
    """Offset of the next gzip member header at or after ``offset`` (``None`` at the end of
    the file) and whether anything but zero padding lies before it."""
    handle.seek(offset)
    tail = b""
    junk = False
    while True:
        block = handle.read(_CHUNK)
        data = tail + block
        at = data.find(_MAGIC)
        if at >= 0:
            return offset + at, junk or bool(data[:at].strip(b"\x00"))
        if not block:
            return None, junk or bool(data.strip(b"\x00"))
        skipped = data[:-2]
        junk = junk or bool(skipped.strip(b"\x00"))
        tail = data[-2:]
        offset += len(skipped)


def _gz_stream(path: Path, notes: list[str]) -> Iterator[object]:
    """Decompressed bytes of a gzip file member by member, ``_OK`` after each clean member.
    A damaged or truncated member (an unterminated one from a crash, a zero-filled region)
    ends with ``_BAD``; reading then resumes at the next member header after that member's
    start, so a member appended behind the damage is still read.  ``notes`` describes damage."""
    with path.open("rb") as handle:
        pos = 0
        resync = False
        while True:
            at, junk = _find_magic(handle, pos)
            if junk and not resync:
                notes.append(f"unreadable bytes before offset {pos if at is None else at}")
                yield _BAD
            if at is None:
                return
            resync = False
            handle.seek(at)
            dec = zlib.decompressobj(31)
            end = at
            failure = ""
            while True:
                data = handle.read(_CHUNK)
                if not data:
                    failure = "truncated"
                    break
                try:
                    out = dec.decompress(data)
                except zlib.error as exc:
                    failure = f"damaged ({exc})"
                    break
                if out:
                    yield out
                if dec.eof:
                    end += len(data) - len(dec.unused_data)
                    break
                end += len(data)
            if failure:
                notes.append(f"member at offset {at} is {failure}")
                yield _BAD
                pos, resync = at + 1, True
            else:
                yield _OK
                pos = end


def _plain_stream(path: Path) -> Iterator[object]:
    with path.open("rb") as handle:
        while block := handle.read(_CHUNK):
            yield block


_TS_INIT = re.compile(rb'"ts_init":\s*(\d+)\s*[,}]')


def _stamp(raw: bytes) -> int | None:
    """``ts_init`` of a recorded line without decoding it, or ``None`` when it cannot be read
    safely that way: the key must come before any nested object or list (the recorder writes
    ``kind``, ``ts_event`` and ``ts_init`` first), so it is the top-level one."""
    found = _TS_INIT.search(raw)
    if found is None:
        return None
    at = found.start()
    nested = raw.find(b"{", 1)
    if 0 <= nested < at:
        return None
    listed = raw.find(b"[")
    if 0 <= listed < at:
        return None
    return int(found.group(1))


def _read_file(target: Path, start_ns: int | None = None) -> Iterator[Event]:
    """Events of one ``.jsonl[.gz]`` file.  A malformed line inside a clean file raises
    ``ValueError``; damage (a truncated or corrupt gzip member, a malformed last line) is
    skipped with one warning naming the file and the number of events kept.  Lines stamped
    before ``start_ns`` are skipped without being decoded."""
    gz = target.suffix == ".gz"
    notes: list[str] = []
    stream = _gz_stream(target, notes) if gz else _plain_stream(target)
    kept = 0
    number = 0
    pending = b""
    last: tuple[int, Exception] | None = None  # malformed, and maybe the last line
    bad: tuple[int, Exception] | None = None  # malformed with lines after it
    chunks = iter(stream)

    def failure(item: tuple[int, Exception]) -> ValueError:
        return ValueError(f"{target}:{item[0]}: {item[1]}")

    def lines() -> Iterator[bytes]:
        nonlocal pending
        for chunk in chunks:
            if chunk is _OK or chunk is _BAD:
                yield chunk  # type: ignore[misc]
                continue
            *whole, pending = (pending + chunk).split(b"\n")  # type: ignore[operator]
            yield from whole
        yield pending

    for raw in lines():
        if raw is _BAD:
            pending, last, bad = b"", None, None
            continue
        if raw is _OK:
            if bad is not None:
                raise failure(bad)
            continue
        number += 1
        raw = raw.strip()
        if not raw:
            continue
        if last is not None:  # that malformed line was not the last one
            if gz:
                bad = bad or last
            else:
                raise failure(last)
            last = None
        if start_ns is not None and (stamp := _stamp(raw)) is not None:
            if stamp < start_ns:
                continue
            start_ns = None  # sorted by ts_init (checked by the merge): the rest is in range
        try:
            event = event_from_dict(json.loads(raw.decode("utf-8")))
        except (ValueError, TypeError, KeyError) as exc:
            last = (number, exc)
            continue
        kept += 1
        yield event
    if bad is not None and not notes:
        raise failure(bad)
    if last is not None:
        notes.append(f"malformed last line {last[0]} ({last[1]})")
    if notes:
        shown = "; ".join(notes[:3]) + (f"; and {len(notes) - 3} more" if len(notes) > 3 else "")
        warnings.warn(
            f"{target}: damaged recording, kept {kept} events ({shown})", RuntimeWarning, 2
        )


def read_jsonl(
    path: str | Path,
    *,
    kinds: Iterable[str] | None = None,
    instruments: Iterable[str] | None = None,
    start_ns: int | None = None,
) -> Iterator[Event]:
    """Events from one JSONL(.gz) file, or from every ``*.jsonl[.gz]`` under a directory
    (merged by time).  A malformed line raises ``ValueError`` naming file and line.  Damage
    left by a crash is skipped instead, with one ``RuntimeWarning`` per file naming how many
    events were kept: a gzip member that was never finished or is corrupt (reading resumes at
    the next member header, so data appended after the damage is kept), and a malformed last
    line.  The other files of a directory are still read.

    ``kinds`` and ``instruments`` keep only those events; in a directory the recorder's file
    names (``<kind>__<VENUE>_<SYMBOL>.jsonl[.gz]``) pick the files, so a recording made with
    ``kinds: "all"`` is read for its market data without parsing (or sort-checking) the order,
    fill and log files, and a large file of another instrument is never opened.

    ``start_ns`` skips the lines stamped (``ts_init``) before it without decoding them, so a
    late window of a long recording is reached quickly; a line it cannot read that way is
    decoded and returned, so filter the result with ``window`` too."""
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
        yield from merge_events(*files, start_ns=start_ns)
        return
    if not target.is_file():
        raise ValueError(f"replay source {target} does not exist")
    if kind_set is not None or wanted is not None:
        for event in read_jsonl(target, start_ns=start_ns):
            if (kind_set is None or event.kind in kind_set) and (
                wanted is None or getattr(event, "instrument", None) in wanted
            ):
                yield event
        return
    yield from _read_file(target, start_ns)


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


def merge_events(*sources: Source, start_ns: int | None = None) -> Iterator[Event]:
    """Merge sources by ``ts_init`` with stable tie-breaking (see the module docstring).
    ``start_ns`` lets file sources skip earlier lines undecoded (see ``read_jsonl``); other
    sources are merged whole, so filter the result with ``window``.

    A trade or fill whose ``(kind, instrument, trade_id)`` an earlier event of *another* source
    carried is dropped, and one ``RuntimeWarning`` counts the drops: two recordings of one
    feed, or one run folder merged twice, must not double the traded volume.  A fill also
    needs the same client order id, because every paper run numbers its fills from 1.  Events
    without a trade id are always kept, and so are repeats inside one source (what the recorded
    run itself received).  Ids are remembered for at least one hour of ``ts_init``, so a long
    replay does not keep every id it passed; a repeat that arrives later than that is kept."""

    def tagged(index: int, source: Source) -> Iterator[tuple[int, int, int, Event]]:
        events = read_jsonl(source, start_ns=start_ns) if isinstance(source, str | Path) else source
        label = str(source) if isinstance(source, str | Path) else f"#{index}"
        for n, event in enumerate(_sorted(events, label)):
            yield event.ts_init, index, n, event

    merged = heapq.merge(*(tagged(i, s) for i, s in enumerate(sources)))
    if len(sources) < 2:
        for _, _, _, event in merged:
            yield event
        return
    # which source supplied the event with this identity first, in two generations of an hour each
    recent: dict[tuple[str, str, str, str], int] = {}
    older = recent
    renew: int | None = None
    dropped = 0
    first = ""
    try:
        for ts, index, _, event in merged:
            trade_id = getattr(event, "trade_id", "")
            if trade_id:
                if renew is None or ts >= renew:
                    older, recent, renew = recent, {}, ts + _ID_MEMORY_NS
                order_id = getattr(event, "client_order_id", "")
                key = (event.kind, getattr(event, "instrument", ""), trade_id, order_id)
                source = recent.get(key)
                if source is None:
                    source = recent[key] = older.get(key, index)
                if source != index:
                    if not dropped:
                        first = f"{key[0]} {trade_id} of {key[1]}"
                    dropped += 1
                    continue
            yield event
    finally:
        if dropped:
            warnings.warn(
                f"merge_events dropped {dropped} event(s) that another source already supplied "
                f"(same kind, instrument and trade id; the first: {first})",
                RuntimeWarning,
                2,
            )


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
