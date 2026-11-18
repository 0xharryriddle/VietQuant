"""Local SQLite stream journal: replay, refusal, retry and process boundaries."""

from __future__ import annotations

import json
import os
import select
import signal
import sqlite3
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

import vietquant
from vietquant.sim.stream import SimulationError

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def stream() -> dict:
    return json.loads((ROOT / "examples/synthetic_stream.json").read_text(encoding="utf-8"))


def _chunk(stream: dict, start: int, stop: int | None = None) -> dict:
    return {"source": stream["source"], "events": stream["events"][start:stop]}


def _cli(tmp_path: Path, *args: object) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "vietquant", *(str(arg) for arg in args)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )


def test_commit_reopen_retry_and_original_replay_parity(tmp_path: Path, stream: dict) -> None:
    db = tmp_path / "journal.sqlite"
    vietquant.create_stream_journal(db, retain_local=True)
    assert db.stat().st_mode & 0o777 == 0o600
    assert vietquant.inspect_stream_journal(db)["chunk_count"] == 0
    first, second = _chunk(stream, 0, 2), _chunk(stream, 2)
    original = deepcopy(first)
    left = vietquant.append_stream_journal(db, "first", first, retain_local=True)
    right = vietquant.append_stream_journal(db, "second", second, retain_local=True)
    assert left["created"] is True and right["created"] is True and first == original
    expected = vietquant.replay_numeric_stream(stream)
    assert left["result"]["events"] + right["result"]["events"] == expected["events"]
    status = vietquant.inspect_stream_journal(db)
    assert status["chunk_count"] == 2 and status["latest_chunk_id"] == "second"
    assert status["checkpoint"] == right["result"]["checkpoint"]
    assert vietquant.get_stream_journal_chunk(db, "first") == left["result"]
    assert vietquant.append_stream_journal(db, "first", first, retain_local=True) == {
        "created": False,
        "result": left["result"],
    }
    with pytest.raises(ValueError, match="different input"):
        vietquant.append_stream_journal(db, "first", second, retain_local=True)
    with pytest.raises(SimulationError, match="without duplicates"):
        vietquant.append_stream_journal(
            db, "third", _chunk(stream, len(stream["events"]) - 1), retain_local=True
        )
    assert vietquant.inspect_stream_journal(db) == status


def test_retention_creation_and_missing_journal_are_fail_closed(
    tmp_path: Path, stream: dict
) -> None:
    db = tmp_path / "journal.sqlite"
    with pytest.raises(ValueError, match="retention"):
        vietquant.create_stream_journal(db)
    assert not db.exists()
    with pytest.raises(ValueError):
        vietquant.inspect_stream_journal(db)
    assert not db.exists()
    victim = tmp_path / "existing"
    victim.write_bytes(b"unchanged")
    with pytest.raises(ValueError):
        vietquant.create_stream_journal(victim, retain_local=True)
    link = tmp_path / "symlink"
    link.symlink_to(victim)
    with pytest.raises(ValueError):
        vietquant.create_stream_journal(link, retain_local=True)
    assert victim.read_bytes() == b"unchanged"
    vietquant.create_stream_journal(db, retain_local=True)
    before = vietquant.inspect_stream_journal(db)
    with pytest.raises(ValueError, match="retention"):
        vietquant.append_stream_journal(db, "one", _chunk(stream, 0, 2))
    for invalid in (
        {},
        {"source": stream["source"], "events": [], "checkpoint": {}},
        {"source": stream["source"], "events": []},
    ):
        with pytest.raises(ValueError):
            vietquant.append_stream_journal(db, "one", invalid, retain_local=True)
    with pytest.raises(ValueError):
        vietquant.get_stream_journal_chunk(db, "missing")
    assert vietquant.inspect_stream_journal(db) == before


def test_invalid_event_source_and_capacity_do_not_advance(tmp_path: Path, stream: dict) -> None:
    db = tmp_path / "journal.sqlite"
    vietquant.create_stream_journal(db, retain_local=True)
    vietquant.append_stream_journal(db, "first", _chunk(stream, 0, 2), retain_local=True)
    before = vietquant.inspect_stream_journal(db)
    bad = _chunk(stream, 2)
    bad["events"] = deepcopy(bad["events"])
    bad["events"][-1]["value"] = "invalid"
    with pytest.raises(ValueError):
        vietquant.append_stream_journal(db, "bad", bad, retain_local=True)
    with pytest.raises(ValueError, match="source mismatch"):
        vietquant.append_stream_journal(
            db, "other", {**_chunk(stream, 2), "source": "other"}, retain_local=True
        )
    with pytest.raises(ValueError, match="request exceeds"):
        vietquant.append_stream_journal(
            db,
            "large",
            {"source": stream["source"], "events": ["x" * 2_100_000]},
            retain_local=True,
        )
    assert vietquant.inspect_stream_journal(db) == before
    event = deepcopy(stream["events"][-1])
    for i in range(2, 33):
        event["sequence"] += 1
        vietquant.append_stream_journal(
            db, str(i), {"source": stream["source"], "events": [event]}, retain_local=True
        )
    assert vietquant.inspect_stream_journal(db)["chunk_count"] == 32
    event["sequence"] += 1
    with pytest.raises(ValueError, match="capacity"):
        vietquant.append_stream_journal(
            db, "overflow", {"source": stream["source"], "events": [event]}, retain_local=True
        )
    assert vietquant.inspect_stream_journal(db)["chunk_count"] == 32
    assert not vietquant.append_stream_journal(
        db, "first", _chunk(stream, 0, 2), retain_local=True
    )["created"]


@pytest.mark.parametrize("corruption", ["count", "result", "result_bool", "request", "missing_row"])
def test_corrupt_history_refuses_read_retry_and_append(
    tmp_path: Path, stream: dict, corruption: str
) -> None:
    db = tmp_path / "journal.sqlite"
    vietquant.create_stream_journal(db, retain_local=True)
    first = _chunk(stream, 0, 2)
    vietquant.append_stream_journal(db, "first", first, retain_local=True)
    with sqlite3.connect(db) as connection:
        if corruption == "count":
            connection.execute("UPDATE metadata SET chunk_count = 2")
        elif corruption == "result":
            connection.execute("UPDATE chunks SET result = ?", (b"{}",))
        elif corruption == "result_bool":
            row = connection.execute("SELECT result FROM chunks WHERE ordinal = 1").fetchone()
            result = json.loads(row[0])
            assert result["events"][0]["sequence"] == 1
            result["events"][0]["sequence"] = True
            encoded = json.dumps(result, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
            connection.execute("UPDATE chunks SET result = ?", (encoded.encode("ascii"),))
        elif corruption == "request":
            connection.execute("UPDATE chunks SET request = ?", (b"{}",))
        else:
            connection.execute("DELETE FROM chunks")
    before = db.read_bytes()
    for operation in (
        lambda: vietquant.inspect_stream_journal(db),
        lambda: vietquant.get_stream_journal_chunk(db, "first"),
        lambda: vietquant.append_stream_journal(db, "first", first, retain_local=True),
        lambda: vietquant.append_stream_journal(db, "next", _chunk(stream, 2), retain_local=True),
    ):
        with pytest.raises(ValueError):
            operation()
        assert db.read_bytes() == before


def test_cli_and_tool_storage_boundary(tmp_path: Path, stream: dict) -> None:
    db, request = tmp_path / "journal.sqlite", tmp_path / "chunk.json"
    request.write_text(json.dumps(_chunk(stream, 0, 2)), encoding="utf-8")
    assert _cli(tmp_path, "stream-journal-init", db).returncode == 2
    assert not db.exists()
    assert _cli(tmp_path, "stream-journal-init", db, "--retain-local").returncode == 0
    assert _cli(tmp_path, "stream-journal-append", db, "first", request).returncode == 2
    first = _cli(tmp_path, "stream-journal-append", db, "first", request, "--retain-local")
    assert first.returncode == 0, first.stderr
    result = json.loads(first.stdout)
    assert result["created"] is True
    retry = _cli(tmp_path, "stream-journal-append", db, "first", request, "--retain-local")
    assert retry.returncode == 0 and json.loads(retry.stdout) == {
        "created": False,
        "result": result["result"],
    }
    assert json.loads(_cli(tmp_path, "stream-journal-get", db, "first").stdout) == result["result"]
    assert json.loads(_cli(tmp_path, "stream-journal-show", db).stdout)["chunk_count"] == 1
    denied = _cli(tmp_path, "stream-journal-get", db, "missing")
    assert denied.returncode == 2 and not denied.stdout
    with pytest.raises(ValueError, match="unknown method"):
        vietquant.invoke_local_tool({"method": "stream_journal_append", "params": {}})
    assert (
        "stream_journal_append"
        not in vietquant.invoke_local_tool({"method": "capabilities", "params": {}})["methods"]
    )


@pytest.mark.skipif(os.name != "posix", reason="process failpoints use POSIX pipes")
@pytest.mark.parametrize("same_input", [True, False])
def test_concurrent_retry_serializes_behind_uncommitted_writer(
    tmp_path: Path, stream: dict, same_input: bool
) -> None:
    db = tmp_path / "journal.sqlite"
    first_file, second_file = tmp_path / "first.json", tmp_path / "second.json"
    first_request = _chunk(stream, 0, 2)
    other_request = deepcopy(first_request)
    if not same_input:
        other_request["events"][0]["value"] = "999"
    first_file.write_text(json.dumps(first_request), encoding="utf-8")
    second_file.write_text(json.dumps(other_request), encoding="utf-8")
    vietquant.create_stream_journal(db, retain_local=True)
    with sqlite3.connect(db) as connection:
        connection.execute(
            "CREATE TRIGGER journal_pause AFTER INSERT ON chunks BEGIN SELECT test_pause(); END"
        )
    worker = r"""
import os, sys
from contextlib import contextmanager
import vietquant
from vietquant.data import stream_journal
role, db, request = sys.argv[1:]
original = stream_journal._open
@contextmanager
def hooked(path, *, writable):
    with original(path, writable=writable) as connection:
        if role == "writer":
            def pause():
                os.write(1, b"INSERTED\n")
                os.read(0, 1)
                return 0
            connection.create_function("test_pause", 0, pause)
        else:
            def trace(statement):
                if statement == "BEGIN IMMEDIATE":
                    os.write(1, b"ATTEMPT\n")
            connection.set_trace_callback(trace)
        yield connection
stream_journal._open = hooked
raise SystemExit(vietquant.main([
    "stream-journal-append", db, "one", request, "--retain-local"
]))
"""
    writer = subprocess.Popen(
        [sys.executable, "-c", worker, "writer", str(db), str(first_file)],
        cwd=tmp_path,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    contender = None
    try:
        assert writer.stdout is not None and writer.stdin is not None
        ready, _, _ = select.select([writer.stdout], [], [], 15)
        assert ready and writer.stdout.readline() == "INSERTED\n"
        contender = subprocess.Popen(
            [sys.executable, "-c", worker, "contender", str(db), str(second_file)],
            cwd=tmp_path,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert contender.stdout is not None
        ready, _, _ = select.select([contender.stdout], [], [], 15)
        assert ready and contender.stdout.readline() == "ATTEMPT\n"
        with pytest.raises(subprocess.TimeoutExpired):
            contender.wait(timeout=0.3)
        writer.stdin.write("x")
        writer.stdin.flush()
        writer_stdout, writer_stderr = writer.communicate(timeout=15)
        contender_stdout, contender_stderr = contender.communicate(timeout=15)
        assert writer.returncode == 0, writer_stderr
        original = json.loads(writer_stdout)
        assert original["created"] is True
        if same_input:
            assert contender.returncode == 0, contender_stderr
            assert json.loads(contender_stdout) == {"created": False, "result": original["result"]}
        else:
            assert contender.returncode == 2 and not contender_stdout
        assert vietquant.get_stream_journal_chunk(db, "one") == original["result"]
        assert vietquant.inspect_stream_journal(db)["chunk_count"] == 1
    finally:
        for child in (writer, contender):
            if child is not None and child.poll() is None:
                child.kill()
                child.communicate(timeout=15)


@pytest.mark.skipif(os.name != "posix", reason="process failpoints use POSIX pipes and SIGKILL")
@pytest.mark.parametrize("stage", ["during_insert", "after_commit"])
def test_process_death_before_and_after_commit_allows_safe_retry(
    tmp_path: Path, stream: dict, stage: str
) -> None:
    db, request = tmp_path / "journal.sqlite", tmp_path / "chunk.json"
    vietquant.create_stream_journal(db, retain_local=True)
    first = _chunk(stream, 0, 2)
    request.write_text(json.dumps(first), encoding="utf-8")
    if stage == "during_insert":
        with sqlite3.connect(db) as connection:
            connection.execute(
                "CREATE TRIGGER journal_pause AFTER INSERT ON chunks BEGIN SELECT test_pause(); END"
            )
    worker = r"""
import os, sys, time
from contextlib import contextmanager
import vietquant
from vietquant.data import stream_journal
stage, db, request = sys.argv[1:]
def pause():
    os.write(1, b"READY\n")
    time.sleep(60)
    return 0
if stage == "during_insert":
    original = stream_journal._open
    @contextmanager
    def hooked(path, *, writable):
        with original(path, writable=writable) as connection:
            connection.create_function("test_pause", 0, pause)
            yield connection
    stream_journal._open = hooked
else:
    original = stream_journal.append_stream_journal
    def hooked(*args, **kwargs):
        result = original(*args, **kwargs)
        pause()
        return result
    stream_journal.append_stream_journal = hooked
raise SystemExit(vietquant.main([
    "stream-journal-append", db, "first", request, "--retain-local"
]))
"""
    child = subprocess.Popen(
        [sys.executable, "-c", worker, stage, str(db), str(request)],
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout is not None
        ready, _, _ = select.select([child.stdout], [], [], 15)
        assert ready and child.stdout.readline() == "READY\n", "worker did not reach failpoint"
        child.kill()
        stdout, stderr = child.communicate(timeout=15)
        assert child.returncode == -signal.SIGKILL and not stdout, stderr
    finally:
        if child.poll() is None:
            child.kill()
            child.communicate(timeout=15)
    with sqlite3.connect(db) as connection:
        assert connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == (
            0 if stage == "during_insert" else 1
        )
        if stage == "during_insert":
            connection.execute("DROP TRIGGER journal_pause")
    assert vietquant.inspect_stream_journal(db)["chunk_count"] == (
        0 if stage == "during_insert" else 1
    )
    retry = _cli(tmp_path, "stream-journal-append", db, "first", request, "--retain-local")
    assert retry.returncode == 0, retry.stderr
    result = json.loads(retry.stdout)
    assert result["created"] is (stage == "during_insert")
    assert result["result"] == vietquant.get_stream_journal_chunk(db, "first")
    second = vietquant.append_stream_journal(db, "second", _chunk(stream, 2), retain_local=True)
    assert (
        result["result"]["events"] + second["result"]["events"]
        == (vietquant.replay_numeric_stream(stream)["events"])
    )
