"""Bounded opt-in SQLite snapshots for caller-supplied local data.

A digest detects accidental payload corruption and enables exact idempotent
replay; it is not evidence of provenance, authorization, or durable backup.
"""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from urllib.parse import quote

_APP_ID = 0x56515231
_VERSION = 1
_MAX_BYTES = 16 * 1024 * 1024
_MAX_SNAPSHOTS = 100
_MAX_BATCH_ITEMS = 16
_MAX_BATCH_BYTES = 32 * 1024 * 1024


class StoreError(ValueError):
    """Local snapshot storage refused an invalid request or encountered an error."""


def _uri(path: Path, mode: str) -> str:
    return f"file:{quote(str(path.absolute()), safe='/')}?mode={mode}"


@contextmanager
def _open(path: Path, *, writable: bool) -> Iterator[sqlite3.Connection]:
    """Open only an existing marked store; never create one implicitly."""
    try:
        connection = sqlite3.connect(_uri(path, "rw" if writable else "ro"), uri=True, timeout=5)
        try:
            app_id = connection.execute("PRAGMA application_id").fetchone()[0]
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if app_id != _APP_ID or version != _VERSION:
                raise StoreError("unrecognized snapshot store or schema version")
            yield connection
        finally:
            connection.close()
    except StoreError:
        raise
    except (sqlite3.Error, OSError, ValueError) as exc:
        raise StoreError("unable to access snapshot store") from exc


def create_store(path: Path, *, retain_local: bool = False) -> None:
    """Create a new empty private file only; refuse existing files and final symlinks.

    If SQLite initialization fails the newly created file is retained, not removed.
    This is not a defense against hostile concurrent directory manipulation.
    """
    if retain_local is not True:
        raise StoreError("explicit local retention intent is required")
    path = Path(path)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        os.close(fd)
    except OSError as exc:
        raise StoreError("unable to create new snapshot store") from exc
    try:
        connection = sqlite3.connect(_uri(path, "rw"), uri=True, timeout=5)
        try:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(f"PRAGMA application_id = {_APP_ID}")
            connection.execute(f"PRAGMA user_version = {_VERSION}")
            connection.execute(
                "CREATE TABLE snapshots (digest TEXT PRIMARY KEY, "
                "payload BLOB NOT NULL) WITHOUT ROWID"
            )
            connection.commit()
        finally:
            connection.close()
    except (sqlite3.Error, OSError, ValueError) as exc:
        raise StoreError("snapshot store initialization failed; created file was retained") from exc


def put_snapshot(path: Path, payload: bytes, *, retain_local: bool = False) -> dict[str, object]:
    """Atomically insert exact bytes, or leave the store unchanged on repeated input.

    Explicit retain_local only records caller intent; it is not proof of rights.
    Payloads and digests remain on disk. No encryption or expiry is provided.
    """
    return put_snapshots(path, [payload], retain_local=retain_local)[0]


def put_snapshots(
    path: Path, payloads: list[bytes], *, retain_local: bool = False
) -> list[dict[str, object]]:
    """Insert a bounded batch in one SQLite transaction, or insert nothing.

    Duplicate inputs have the same ID; only the first newly inserted occurrence
    reports ``created``. Callers validate payload meaning before this opaque store
    boundary. Retention intent is not authorization or verified data rights.
    """
    if retain_local is not True:
        raise StoreError("explicit local retention intent is required")
    if not isinstance(payloads, list):
        raise StoreError("snapshot batch must contain 1 to 16 payloads")
    payloads = list(payloads)
    if not 1 <= len(payloads) <= _MAX_BATCH_ITEMS:
        raise StoreError("snapshot batch must contain 1 to 16 payloads")
    if any(not isinstance(item, bytes) or not item or len(item) > _MAX_BYTES for item in payloads):
        raise StoreError("snapshot payload must contain 1 to 16777216 bytes")
    if sum(map(len, payloads)) > _MAX_BATCH_BYTES:
        raise StoreError("snapshot batch exceeds the 32 MiB payload limit")
    by_digest: dict[str, bytes] = {}
    digests = []
    for payload in payloads:
        digest = sha256(payload).hexdigest()
        if digest in by_digest and by_digest[digest] != payload:
            raise StoreError("snapshot batch digest conflict")
        by_digest[digest] = payload
        digests.append(digest)
    existing: set[str] = set()
    with _open(Path(path), writable=True) as connection:
        connection.execute("BEGIN IMMEDIATE")
        for digest, payload in by_digest.items():
            row = connection.execute(
                "SELECT length(payload), CASE WHEN length(payload) <= ? THEN payload END "
                "FROM snapshots WHERE digest = ?",
                (_MAX_BYTES, digest),
            ).fetchone()
            if row is not None:
                if row[0] != len(payload) or row[1] != payload:
                    raise StoreError("stored snapshot digest conflict")
                existing.add(digest)
        new = [(digest, payload) for digest, payload in by_digest.items() if digest not in existing]
        count = connection.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0]
        if new and count + len(new) > _MAX_SNAPSHOTS:
            raise StoreError("snapshot store capacity exceeded")
        connection.executemany("INSERT INTO snapshots (digest, payload) VALUES (?, ?)", new)
        connection.commit()
    seen = set(existing)
    results = []
    for digest in digests:
        results.append({"snapshot_id": digest, "created": digest not in seen})
        seen.add(digest)
    return results


def _validate_snapshot_id(snapshot_id: object) -> None:
    if (
        not isinstance(snapshot_id, str)
        or len(snapshot_id) != 64
        or any(character not in "0123456789abcdef" for character in snapshot_id)
    ):
        raise StoreError("invalid snapshot id")


def snapshot_presence(path: Path, payloads: list[bytes]) -> list[bool]:
    """Compare bounded expected bytes to a consistent read of the existing store."""
    if not isinstance(payloads, list):
        raise StoreError("snapshot lookup must contain 1 to 32 payloads")
    payloads = list(payloads)
    if not 1 <= len(payloads) <= 32:
        raise StoreError("snapshot lookup must contain 1 to 32 payloads")
    if any(not isinstance(item, bytes) or not item or len(item) > _MAX_BYTES for item in payloads):
        raise StoreError("snapshot payload must contain 1 to 16777216 bytes")
    if sum(map(len, payloads)) > _MAX_BATCH_BYTES:
        raise StoreError("snapshot lookup exceeds the 32 MiB payload limit")
    results = []
    with _open(Path(path), writable=False) as connection:
        connection.execute("BEGIN")
        for expected in payloads:
            snapshot_id = sha256(expected).hexdigest()
            row = connection.execute(
                "SELECT length(payload), CASE WHEN length(payload) = ? THEN payload END "
                "FROM snapshots WHERE digest = ?",
                (len(expected), snapshot_id),
            ).fetchone()
            if row is None:
                results.append(False)
                continue
            if row[0] != len(expected) or not isinstance(row[1], bytes) or row[1] != expected:
                raise StoreError("stored snapshot digest conflict")
            results.append(True)
    return results


def get_snapshot(path: Path, snapshot_id: str) -> bytes:
    """Read and verify exact bytes by lowercase SHA-256, without exposing paths."""
    _validate_snapshot_id(snapshot_id)
    with _open(Path(path), writable=False) as connection:
        row = connection.execute(
            "SELECT length(payload), CASE WHEN length(payload) <= ? THEN payload END "
            "FROM snapshots WHERE digest = ?",
            (_MAX_BYTES, snapshot_id),
        ).fetchone()
    if row is None:
        raise StoreError("snapshot not found")
    payload = row[1]
    if not isinstance(payload, bytes) or row[0] != len(payload) or len(payload) > _MAX_BYTES:
        raise StoreError("invalid stored snapshot payload")
    if sha256(payload).hexdigest() != snapshot_id:
        raise StoreError("snapshot payload failed integrity check")
    return payload


def get_snapshots(path: Path, snapshot_ids: list[str]) -> list[bytes]:
    """Read a bounded, ordered group in one SQLite snapshot and verify every digest."""
    if not isinstance(snapshot_ids, list):
        raise StoreError("snapshot group must be a list of 2 to 16 unique ids")
    snapshot_ids = list(snapshot_ids)
    if not 2 <= len(snapshot_ids) <= 16:
        raise StoreError("snapshot group must be a list of 2 to 16 unique ids")
    for snapshot_id in snapshot_ids:
        _validate_snapshot_id(snapshot_id)
    if len(set(snapshot_ids)) != len(snapshot_ids):
        raise StoreError("snapshot group ids must be unique")
    result = []
    total = 0
    with _open(Path(path), writable=False) as connection:
        connection.execute("BEGIN")
        for snapshot_id in snapshot_ids:
            length_row = connection.execute(
                "SELECT length(payload) FROM snapshots WHERE digest = ?", (snapshot_id,)
            ).fetchone()
            if length_row is None:
                raise StoreError("snapshot not found")
            length = length_row[0]
            if not isinstance(length, int) or not 1 <= length <= _MAX_BYTES:
                raise StoreError("invalid stored snapshot payload")
            total += length
            if total > _MAX_BATCH_BYTES:
                raise StoreError("snapshot group exceeds the 32 MiB limit")
            payload = connection.execute(
                "SELECT payload FROM snapshots WHERE digest = ?", (snapshot_id,)
            ).fetchone()[0]
            if not isinstance(payload, bytes) or len(payload) != length:
                raise StoreError("invalid stored snapshot payload")
            if sha256(payload).hexdigest() != snapshot_id:
                raise StoreError("snapshot payload failed integrity check")
            result.append(payload)
    return result
