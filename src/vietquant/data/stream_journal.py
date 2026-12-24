"""Bounded opt-in local journal for one offline numeric replacement stream.

A SQLite transaction commits each input and its complete replay result together.
The journal is unencrypted and cannot authenticate data or prevent DB rollback.
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from vietquant.core.jsonio import _load_strict_json, _validate_json_unicode
from vietquant.data.store import _uri
from vietquant.market.profile import _fields, _text
from vietquant.sim.stream import replay_numeric_stream_chunk

_APP_ID = 0x56515331
_VERSION = 1
_MAX_CHUNKS = 32
_MAX_REQUEST_BYTES = 2 * 1024 * 1024
_MAX_RESULT_BYTES = 4 * 1024 * 1024
_MAX_HISTORY_BYTES = 16 * 1024 * 1024
_WARNINGS = [
    "local journal is unencrypted and contains caller-supplied data",
    "history checks do not authenticate the source or prevent database rollback",
    "transaction does not include external consumers or their side effects",
    "numeric replacement replay is not a qualified feed, paper trading or live execution",
]


class StreamJournalError(ValueError):
    """A local stream journal operation was refused or could not be completed."""


def _encoded(value: object) -> bytes:
    _validate_json_unicode(value)
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode(
        "ascii"
    )


@contextmanager
def _open(path: Path, *, writable: bool) -> Iterator[sqlite3.Connection]:
    """Open only an existing journal with the expected application and schema IDs."""
    try:
        connection = sqlite3.connect(_uri(path, "rw" if writable else "ro"), uri=True, timeout=5)
        try:
            if (
                connection.execute("PRAGMA application_id").fetchone()[0] != _APP_ID
                or connection.execute("PRAGMA user_version").fetchone()[0] != _VERSION
            ):
                raise StreamJournalError("unrecognized stream journal or schema version")
            yield connection
        finally:
            connection.close()
    except sqlite3.Error as exc:
        raise StreamJournalError("unable to access stream journal") from exc


def create_stream_journal(path: Path, *, retain_local: bool = False) -> None:
    """Create a new private journal; keep the file if initialization fails."""
    if retain_local is not True:
        raise StreamJournalError("explicit local retention intent is required")
    path = Path(path)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        os.close(fd)
    except OSError as exc:
        raise StreamJournalError("unable to create new stream journal") from exc
    try:
        connection = sqlite3.connect(_uri(path, "rw"), uri=True, timeout=5)
        try:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(f"PRAGMA application_id = {_APP_ID}")
            connection.execute(f"PRAGMA user_version = {_VERSION}")
            connection.execute(
                "CREATE TABLE metadata (id INTEGER PRIMARY KEY CHECK (id = 1), "
                "source TEXT NOT NULL, chunk_count INTEGER NOT NULL)"
            )
            connection.execute("INSERT INTO metadata VALUES (1, '', 0)")
            connection.execute(
                "CREATE TABLE chunks (ordinal INTEGER PRIMARY KEY, chunk_id TEXT NOT NULL UNIQUE, "
                "request BLOB NOT NULL, result BLOB NOT NULL)"
            )
            connection.commit()
        finally:
            connection.close()
    except (sqlite3.Error, OSError, ValueError) as exc:
        raise StreamJournalError(
            "journal initialization failed; created file was retained"
        ) from exc


def _request_bytes(request: object) -> bytes:
    data = _fields(request, {"source", "events"})
    _text(data["source"], "source")
    if not isinstance(data["events"], list) or not 1 <= len(data["events"]) <= 10_000:
        raise StreamJournalError("events must contain between 1 and 10000 entries")
    encoded = _encoded(data)
    if len(encoded) > _MAX_REQUEST_BYTES:
        raise StreamJournalError("stream chunk request exceeds 2 MiB")
    return encoded


def _result(chunk_id: str, request: dict[str, Any], checkpoint: object | None) -> dict[str, Any]:
    replay_request = dict(request)
    if checkpoint is not None:
        replay_request["checkpoint"] = checkpoint
    replay = replay_numeric_stream_chunk(replay_request)
    return {
        "mode": "local_stream_journal",
        "chunk_id": chunk_id,
        "source": replay["source"],
        "events": replay["events"],
        "synchronized": replay["synchronized"],
        "checkpoint": replay["checkpoint"],
        "warnings": list(_WARNINGS),
    }


def _history(
    connection: sqlite3.Connection,
) -> tuple[list[tuple[str, bytes, dict[str, Any]]], object | None]:
    """Validate and replay the entire bounded history within the caller's transaction."""
    metadata = connection.execute("SELECT id, source, chunk_count FROM metadata LIMIT 2").fetchall()
    if len(metadata) != 1:
        raise StreamJournalError("invalid stream journal metadata")
    identifier, source, count = metadata[0]
    if identifier != 1 or type(count) is not int or not 0 <= count <= _MAX_CHUNKS:
        raise StreamJournalError("invalid stream journal metadata")
    if not isinstance(source, str) or (count == 0 and source != ""):
        raise StreamJournalError("invalid stream journal source")
    if count:
        _text(source, "stored source")
    rows = connection.execute(
        "SELECT ordinal, chunk_id, length(request), length(result), "
        "CASE WHEN length(request) <= ? THEN request END, "
        "CASE WHEN length(result) <= ? THEN result END FROM chunks ORDER BY ordinal LIMIT ?",
        (_MAX_REQUEST_BYTES, _MAX_RESULT_BYTES, _MAX_CHUNKS + 1),
    )
    history = []
    seen: set[str] = set()
    checkpoint: object | None = None
    total = 0
    for ordinal, chunk_id, request_size, result_size, request_bytes, result_bytes in rows:
        if (
            ordinal != len(history) + 1
            or type(request_size) is not int
            or type(result_size) is not int
            or not 0 < request_size <= _MAX_REQUEST_BYTES
            or not 0 < result_size <= _MAX_RESULT_BYTES
            or not isinstance(request_bytes, bytes)
            or not isinstance(result_bytes, bytes)
            or len(request_bytes) != request_size
            or len(result_bytes) != result_size
        ):
            raise StreamJournalError("invalid stream journal chunk")
        total += request_size + result_size
        if total > _MAX_HISTORY_BYTES:
            raise StreamJournalError("stream journal history exceeds its size limit")
        try:
            _text(chunk_id, "stored chunk id")
            if chunk_id in seen:
                raise ValueError("duplicate stored chunk id")
            seen.add(chunk_id)
            request = _load_strict_json(request_bytes)
            stored = _load_strict_json(result_bytes)
            if _request_bytes(request) != request_bytes or not isinstance(request, dict):
                raise ValueError("noncanonical request")
            if request["source"] != source:
                raise ValueError("source mismatch")
            expected = _result(chunk_id, request, checkpoint)
            if _encoded(stored) != result_bytes or result_bytes != _encoded(expected):
                raise ValueError("result mismatch")
        except (ValueError, TypeError, UnicodeError, RecursionError) as exc:
            raise StreamJournalError("stream journal history failed validation") from exc
        checkpoint = expected["checkpoint"]
        history.append((chunk_id, request_bytes, expected))
    if len(history) != count:
        raise StreamJournalError("stream journal count does not match history")
    return history, checkpoint


def append_stream_journal(
    path: Path, chunk_id: str, request: object, *, retain_local: bool = False
) -> dict[str, Any]:
    """Atomically store one validated chunk, or return an exact committed retry.

    A retry requires the same chunk ID and canonical request, even after later
    chunks. The transaction does not include any external downstream consumer.
    """
    if retain_local is not True:
        raise StreamJournalError("explicit local retention intent is required")
    _text(chunk_id, "chunk id")
    request_bytes = _request_bytes(request)
    frozen = _load_strict_json(request_bytes)
    assert isinstance(frozen, dict)  # _request_bytes encodes the request's field dict
    with _open(Path(path), writable=True) as connection:
        connection.execute("BEGIN IMMEDIATE")
        history, checkpoint = _history(connection)
        for prior_id, prior_request, prior_result in history:
            if prior_id == chunk_id:
                if prior_request != request_bytes:
                    raise StreamJournalError("chunk id already identifies different input")
                return {"created": False, "result": prior_result}
        if len(history) >= _MAX_CHUNKS:
            raise StreamJournalError("stream journal chunk capacity exceeded")
        if history and frozen["source"] != history[0][2]["source"]:
            raise StreamJournalError("stream journal source mismatch")
        result = _result(chunk_id, frozen, checkpoint)
        result_bytes = _encoded(result)
        if len(result_bytes) > _MAX_RESULT_BYTES:
            raise StreamJournalError("stream chunk result exceeds 4 MiB")
        used = sum(
            len(prior_request) + len(_encoded(prior_result))
            for _, prior_request, prior_result in history
        )
        if used + len(request_bytes) + len(result_bytes) > _MAX_HISTORY_BYTES:
            raise StreamJournalError("stream journal history exceeds its size limit")
        connection.execute(
            "INSERT INTO chunks (ordinal, chunk_id, request, result) VALUES (?, ?, ?, ?)",
            (len(history) + 1, chunk_id, request_bytes, result_bytes),
        )
        connection.execute(
            "UPDATE metadata SET source = ?, chunk_count = ? WHERE id = 1",
            (frozen["source"], len(history) + 1),
        )
        connection.commit()
    return {"created": True, "result": result}


def inspect_stream_journal(path: Path) -> dict[str, Any]:
    """Read a transaction-consistent, validated summary without opening for writing."""
    with _open(Path(path), writable=False) as connection:
        connection.execute("BEGIN")
        history, checkpoint = _history(connection)
    return {
        "source": history[0][2]["source"] if history else None,
        "chunk_count": len(history),
        "latest_chunk_id": history[-1][0] if history else None,
        "checkpoint": checkpoint,
        "warnings": list(_WARNINGS),
    }


def get_stream_journal_chunk(path: Path, chunk_id: str) -> dict[str, Any]:
    """Return one stored result only after validating the complete bounded history."""
    _text(chunk_id, "chunk id")
    with _open(Path(path), writable=False) as connection:
        connection.execute("BEGIN")
        history, _ = _history(connection)
    for prior_id, _, result in history:
        if prior_id == chunk_id:
            return result
    raise StreamJournalError("stream journal chunk not found")
