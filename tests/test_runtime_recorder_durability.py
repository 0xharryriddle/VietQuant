"""Recorder durability (bounded loss on a crash) and tolerant readers for damaged recordings."""

from __future__ import annotations

import gzip
import json
import os
import time
from decimal import Decimal

import pytest

from vietquant.runtime.events import TradeTick
from vietquant.runtime.recorder import JsonlSink, Recorder
from vietquant.runtime.replay import merge_events, read_jsonl

T0 = 1_700_000_000_000_000_000
DAY = 86_400_000_000_000


def trade(i: int, instrument: str = "X:A", base: int = T0) -> TradeTick:
    return TradeTick(
        ts_event=base + i,
        ts_init=base + i,
        instrument=instrument,
        price=Decimal("10.5"),
        size=Decimal(1),
        trade_id=f"t{i}",
    )


def line(i: int) -> bytes:
    return json.dumps(trade(i).to_dict(), separators=(",", ":")).encode() + b"\n"


def member(first: int, count: int) -> bytes:
    return gzip.compress(b"".join(line(i) for i in range(first, first + count)))


def ids(events) -> list[int]:
    return [int(e.trade_id[1:]) for e in events]


def read_warned(path, **kw) -> tuple[list[int], list[str]]:
    with pytest.warns(RuntimeWarning) as caught:
        got = ids(read_jsonl(path, **kw))
    return got, [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]


def test_sync_ends_the_gzip_member_and_fsyncs(tmp_path, monkeypatch):
    synced: list[int] = []
    real = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (synced.append(fd), real(fd))[1])
    sink = JsonlSink(tmp_path, compress=True)
    for i in range(5):
        sink.write(trade(i))
    sink.sync()
    assert len(synced) == 1
    (path,) = tmp_path.rglob("*.jsonl.gz")
    # not closed yet, but everything written so far is a complete member with its trailer
    assert gzip.decompress(path.read_bytes()).count(b"\n") == 5
    sink.sync()
    assert len(synced) == 1  # nothing new was written: no empty member, no extra fsync
    sink.write(trade(5))
    sink.close()
    assert ids(read_jsonl(tmp_path)) == [0, 1, 2, 3, 4, 5]
    assert len(synced) == 2


def test_crash_after_sync_loses_only_what_came_after(tmp_path):
    sink = JsonlSink(tmp_path, compress=True)
    for i in range(10):
        sink.write(trade(i))
    sink.sync()
    for i in range(10, 15):
        sink.write(trade(i))
    sink.flush()  # in the OS buffer, member unterminated: as after SIGKILL
    (path,) = tmp_path.rglob("*.jsonl.gz")
    crashed = tmp_path / "copy" / path.name
    crashed.parent.mkdir()
    crashed.write_bytes(path.read_bytes())
    sink.close()
    got, messages = read_warned(crashed)
    assert got[:10] == list(range(10)) and set(got) <= set(range(15))
    assert len(messages) == 1 and "kept" in messages[0] and crashed.name in messages[0]


def test_file_truncated_mid_member_keeps_everything_before(tmp_path):
    path = tmp_path / "trade__X_A.jsonl.gz"
    first, second = member(0, 50), member(50, 50)
    path.write_bytes(first + second[: len(second) // 2])
    got, messages = read_warned(path)
    assert got[:50] == list(range(50))
    assert got == list(range(len(got))) and len(got) < 100
    assert len(messages) == 1 and f"kept {len(got)} events" in messages[0]


def test_zero_filled_region_then_a_valid_appended_member(tmp_path):
    path = tmp_path / "trade__X_A.jsonl.gz"
    a, b, c = member(0, 30), member(30, 400), member(1000, 20)
    damaged = bytearray(b)
    cut = len(damaged) // 2
    damaged[cut : cut + 600] = bytes(600)  # unsynced page cache lost: zeros
    path.write_bytes(a + bytes(damaged) + c)
    got, messages = read_warned(path)
    assert got[:30] == list(range(30))
    assert got[-20:] == list(range(1000, 1020))  # the member appended after the damage
    assert got[:-20] == list(range(len(got) - 20))  # a clean prefix of the damaged member
    assert len(messages) == 1


def test_unterminated_member_followed_by_an_appended_member(tmp_path):
    # what the old recorder left behind: a restart appended to an unfinished gzip stream
    path = tmp_path / "trade__X_A.jsonl.gz"
    unfinished = member(0, 200)[:-300]
    path.write_bytes(unfinished + member(5000, 10))
    got, _ = read_warned(path)
    assert got[-10:] == list(range(5000, 5010))
    assert got[:-10] == list(range(len(got) - 10))


def test_trailing_zero_padding_is_not_damage(tmp_path, recwarn):
    path = tmp_path / "trade__X_A.jsonl.gz"
    path.write_bytes(member(0, 3) + bytes(512) + member(3, 3) + bytes(100))
    assert ids(read_jsonl(path)) == [0, 1, 2, 3, 4, 5]
    assert not recwarn.list


@pytest.mark.parametrize("gz", [False, True])
def test_partial_last_json_line_is_dropped_with_a_warning(tmp_path, gz):
    body = b"".join(line(i) for i in range(4)) + line(4)[:20]
    path = tmp_path / ("trade__X_A.jsonl.gz" if gz else "trade__X_A.jsonl")
    path.write_bytes(gzip.compress(body) if gz else body)
    got, messages = read_warned(path)
    assert got == [0, 1, 2, 3]
    assert len(messages) == 1 and "kept 4 events" in messages[0] and "last line" in messages[0]


def test_a_malformed_line_in_a_clean_file_still_raises(tmp_path):
    path = tmp_path / "trade__X_A.jsonl.gz"
    path.write_bytes(gzip.compress(line(0) + b"{oops\n" + line(1)))
    with pytest.raises(ValueError, match=r"trade__X_A.jsonl.gz:2"):
        list(read_jsonl(path))


def test_a_damaged_file_does_not_abort_the_directory_merge(tmp_path):
    run = tmp_path / "2023-11-14" / "run-000000-aaaa"
    run.mkdir(parents=True)
    (run / "trade__X_A.jsonl.gz").write_bytes(member(0, 40)[:-9])  # trailer missing
    other = JsonlSink(tmp_path / "other", compress=True)
    for i in range(40):
        other.write(trade(i, instrument="X:B"))
    other.close()
    dest = run / "trade__X_B.jsonl.gz"
    dest.write_bytes(next((tmp_path / "other").rglob("*.jsonl.gz")).read_bytes())
    with pytest.warns(RuntimeWarning, match="trade__X_A"):
        merged = list(merge_events(tmp_path / "2023-11-14"))
    assert sum(1 for e in merged if e.instrument == "X:B") == 40
    assert sum(1 for e in merged if e.instrument == "X:A") >= 30


def test_day_rollover_closes_the_previous_days_files(tmp_path):
    sink = JsonlSink(tmp_path, compress=True)
    sink.write(trade(1))
    sink.write(trade(2, base=T0 + DAY))
    assert [p.parent.parent.name for p in sink._open] == ["2023-11-15"]
    old = next(p for p in tmp_path.rglob("*.jsonl.gz") if p.parent.parent.name == "2023-11-14")
    assert gzip.decompress(old.read_bytes()).count(b"\n") == 1  # terminated without close()
    sink.close()
    assert ids(read_jsonl(tmp_path)) == [1, 2]


def test_recorder_tick_syncs_on_the_interval_only():
    class Counting:
        syncs = 0

        def write(self, event) -> None: ...
        def flush(self) -> None: ...
        def close(self) -> None: ...
        def sync(self) -> None:
            self.syncs += 1

    sink = Counting()
    recorder = Recorder(sink, sync_every_s=5.0)
    start = recorder._next_sync - 5.0
    assert not recorder.tick(start + 4.9) and sink.syncs == 0
    assert recorder.tick(start + 5.0) and sink.syncs == 1
    assert not recorder.tick(start + 9.9) and recorder.tick(start + 10.0) and sink.syncs == 2


# -- `feed record` -----------------------------------------------------------------------------


class Tape:
    """A provider that sends ``burst`` trades at once and then goes quiet (or keeps going)."""

    def __init__(self, burst: int, forever: bool = False) -> None:
        self.burst = burst
        self.forever = forever

    async def stream(self, symbols, channels):
        import asyncio

        for i in range(self.burst):
            yield trade(i)
        n = self.burst
        while True:
            await asyncio.sleep(0.02 if self.forever else 30)
            n += 1
            if self.forever:
                yield trade(n)

    async def close(self) -> None:
        return None


def test_feed_record_syncs_on_a_timer_even_while_the_feed_is_quiet(tmp_path):
    import asyncio

    from vietquant.cli.live import _stream

    sink = JsonlSink(tmp_path, compress=True)
    seen: list[int] = []

    def tick() -> None:
        sink.sync()
        (path,) = tmp_path.rglob("*.jsonl.gz")
        seen.append(gzip.decompress(path.read_bytes()).count(b"\n"))  # complete members only

    count = asyncio.run(_stream(Tape(3), ["X"], [], 0.5, sink.write, tick=tick, tick_s=0.05))
    assert count == 3
    assert len(seen) >= 4 and set(seen) == {3}  # ticks kept coming during the quiet period
    sink.close()


def test_feed_record_closes_cleanly_on_sigterm_and_sigint(tmp_path):
    import asyncio
    import signal

    from vietquant.cli.live import _stream

    for sig in (signal.SIGTERM, signal.SIGINT):
        out = tmp_path / sig.name
        sink = JsonlSink(out, compress=True)

        async def run(sink=sink, sig=sig) -> int:
            asyncio.get_running_loop().call_later(0.3, os.kill, os.getpid(), sig)
            return await _stream(Tape(1, forever=True), ["X"], [], 30, sink.write, tick=sink.sync)

        started = time.monotonic()
        count = asyncio.run(run())
        sink.close()
        assert time.monotonic() - started < 10 and count > 1
        assert len(list(read_jsonl(out))) == count  # every event is on disk, files terminated
