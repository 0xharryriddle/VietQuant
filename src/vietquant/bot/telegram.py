"""Telegram Bot API over the standard library: long polling in, a rate-limited sender out.

Two threads talk to ``https://api.telegram.org``, each over its own persistent HTTPS
connection (``http.client`` keep-alive, one TLS handshake per connection rather than per call):

* the **poller** calls ``getUpdates`` with a long-poll timeout and hands each batch to the
  asyncio loop with ``call_soon_threadsafe``; the offset is advanced after every answer, so an
  update is confirmed once and never handled twice;
* the **sender** drains a priority queue of outgoing calls.  It keeps Telegram's broadcasting
  guidance (bots FAQ, "My bot is hitting limits"): about one message a second per chat with
  short bursts, 20 a minute in a group, 30 a second in total; a ``429`` answer parks that chat
  for ``retry_after`` seconds and the call is retried.  Edits that replace a pending edit of the
  same message are merged, so a dashboard never queues stale frames.  Urgent messages (kill
  switch, session crash, stalled loop) are retried with a capped backoff for up to a day and
  kept in an outbox file until Telegram has taken them, so an outage of any length delays
  them and a restart still delivers them; one summary line tells how many arrived late;
* a **watchdog** thread alerts through the sender when the event loop stops beating, which the
  loop itself could not do, and says when it recovered.

Nothing here knows about trading; :class:`TelegramTransport` adapts the two threads to the
transport interface the bot core uses (:mod:`vietquant.bot.core`).  The token is only ever in
the request path; every error text passes through :func:`redact`.
"""

from __future__ import annotations

import asyncio
import heapq
import http.client
import itertools
import json
import logging
import random
import secrets
import socket
import sys
import threading
import time
import traceback
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib import parse

from vietquant.core.net import is_loopback

__all__ = [
    "MAX_TEXT",
    "TelegramApi",
    "TelegramError",
    "TelegramTransport",
    "redact",
]

log = logging.getLogger("vietquant.bot.telegram")

#: Characters of one message after entity parsing (``sendMessage``: 1-4096).
MAX_TEXT = 4096
_UPDATES = ("message", "callback_query")
URGENT_DEADLINE_S = 24 * 3600.0  # an urgent message is retried this long
_URGENT_BACKOFF_S = 60.0
_OUTBOX_MAX = 200


class TelegramError(Exception):
    """A Bot API call that failed: ``code`` is the HTTP-like ``error_code`` (0 for a network
    error), ``retry_after`` the flood-control wait in seconds when the API gave one."""

    def __init__(self, code: int, description: str, retry_after: float | None = None) -> None:
        super().__init__(f"{code}: {description}" if code else description)
        self.code = code
        self.description = description
        self.retry_after = retry_after


def redact(text: str, token: str) -> str:
    """``text`` with the bot token (and its numeric bot id prefix kept) replaced by ``***``."""
    return text.replace(token, "***") if token else text


class TelegramApi:
    """One persistent connection to the Bot API.  Not thread-safe: give each thread its own.

    ``api_base`` must be ``https://`` (``http://`` only for a loopback test server)."""

    def __init__(self, token: str, *, api_base: str = "https://api.telegram.org") -> None:
        if not token or any(c.isspace() for c in token):
            raise ValueError("the bot token is empty or contains whitespace")
        parts = parse.urlsplit(api_base)
        if not parts.hostname or not (
            parts.scheme == "https" or (parts.scheme == "http" and is_loopback(parts.hostname))
        ):
            raise ValueError("api_base must be https:// (http:// only for loopback hosts)")
        self._token = token
        self._https = parts.scheme == "https"
        self._host = parts.hostname
        self._port = parts.port
        self._prefix = f"{parts.path.rstrip('/')}/bot{token}/"
        self._conn: http.client.HTTPConnection | None = None
        self._lock = threading.Lock()
        self._closed = False

    def _connection(self, timeout: float) -> http.client.HTTPConnection:
        conn = self._conn
        if conn is None:
            cls = http.client.HTTPSConnection if self._https else http.client.HTTPConnection
            conn = self._conn = cls(self._host, self._port, timeout=timeout)
        conn.timeout = timeout
        if conn.sock is not None:
            conn.sock.settimeout(timeout)
        return conn

    def close(self) -> None:
        """Drop the connection for good; a call blocked in another thread returns with an
        error instead of reconnecting."""
        with self._lock:
            self._closed = True
            conn, self._conn = self._conn, None
        if conn is not None:
            sock = conn.sock
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            conn.close()

    def call(
        self,
        method: str,
        params: Mapping[str, Any] | None = None,
        *,
        timeout: float = 15.0,
        files: Mapping[str, tuple[str, bytes, str]] | None = None,
    ) -> Any:
        """POST ``method`` and return its ``result``.  ``files`` (field -> (file name, bytes,
        content type)) sends ``multipart/form-data`` with ``params`` as text fields.  Raises
        :class:`TelegramError`; a dropped keep-alive connection is reopened once."""
        if files:
            body, content_type = _multipart(params or {}, files)
        else:
            body = json.dumps(dict(params or {}), separators=(",", ":"), ensure_ascii=False)
            body, content_type = body.encode(), "application/json"
        headers = {"Content-Type": content_type, "Content-Length": str(len(body))}
        for attempt in (0, 1):
            try:
                with self._lock:
                    conn = self._connection(timeout)
                conn.request("POST", self._prefix + method, body=body, headers=headers)
                response = conn.getresponse()
                raw = response.read()
                status = response.status
                break
            except (http.client.HTTPException, OSError) as exc:
                with self._lock:
                    if self._conn is not None:
                        self._conn.close()
                        self._conn = None
                if attempt == 1 or self._closed or isinstance(exc, TimeoutError | socket.timeout):
                    raise TelegramError(
                        0, redact(f"{type(exc).__name__}: {exc}", self._token)
                    ) from None
        try:
            payload = json.loads(raw)
        except ValueError:
            raise TelegramError(status, f"HTTP {status}, not JSON") from None
        if not isinstance(payload, dict):
            raise TelegramError(status, "unexpected answer")
        if payload.get("ok") is True:
            return payload.get("result")
        extra = payload.get("parameters") or {}
        retry = extra.get("retry_after") if isinstance(extra, dict) else None
        raise TelegramError(
            int(payload.get("error_code") or status),
            redact(str(payload.get("description") or "error"), self._token),
            float(retry) if isinstance(retry, int | float) else None,
        )


def _multipart(
    fields: Mapping[str, Any], files: Mapping[str, tuple[str, bytes, str]]
) -> tuple[bytes, str]:
    boundary = "vq" + secrets.token_hex(12)
    parts: list[bytes] = []
    for name, value in fields.items():
        text = value if isinstance(value, str) else json.dumps(value, separators=(",", ":"))
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n'.encode()
            + text.encode()
            + b"\r\n"
        )
    for name, (filename, data, ctype) in files.items():
        safe = filename.replace('"', "").replace("\r", "").replace("\n", "")
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; '
            f'filename="{safe}"\r\nContent-Type: {ctype}\r\n\r\n'.encode()
            + data
            + b"\r\n"
        )
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


# -- outgoing queue ----------------------------------------------------------------------------


@dataclass(order=True)
class _Job:
    priority: int
    seq: int
    method: str = field(compare=False)
    params: dict[str, Any] = field(compare=False)
    chat: int | str | None = field(compare=False)
    done: Callable[[Any, TelegramError | None], None] | None = field(compare=False, default=None)
    files: Mapping[str, tuple[str, bytes, str]] | None = field(compare=False, default=None)
    key: tuple[Any, ...] | None = field(compare=False, default=None)
    tries: int = field(compare=False, default=0)
    urgent: bool = field(compare=False, default=False)
    created: float = field(compare=False, default_factory=time.time)
    outbox_id: str | None = field(compare=False, default=None)
    replayed: bool = field(compare=False, default=False)


class _Outbox:
    """Urgent messages not yet delivered, in a JSON-lines file that is rewritten on every
    change (a handful of lines at most): what a restart replays."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._items: dict[str, dict[str, Any]] = {}
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                item = json.loads(line)
                if isinstance(item, dict) and isinstance(item.get("id"), str):
                    self._items[item["id"]] = item
        except (OSError, ValueError):
            pass

    def items(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._items.values())

    def add(self, item: dict[str, Any]) -> None:
        with self._lock:
            self._items[item["id"]] = item
            while len(self._items) > _OUTBOX_MAX:  # the oldest go first
                del self._items[next(iter(self._items))]
            self._write()

    def remove(self, outbox_id: str) -> None:
        with self._lock:
            if self._items.pop(outbox_id, None) is not None:
                self._write()

    def _write(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(
                "".join(json.dumps(i, separators=(",", ":")) + "\n" for i in self._items.values()),
                encoding="utf-8",
            )
            tmp.replace(self.path)
        except OSError as exc:
            log.warning("cannot write the alert outbox %s: %s", self.path, exc)


class _Bucket:
    """Token bucket: ``capacity`` messages at once, refilled at ``rate`` per second."""

    __slots__ = ("capacity", "rate", "tokens", "stamp", "blocked_until")

    def __init__(self, capacity: float, rate: float) -> None:
        self.capacity = capacity
        self.rate = rate
        self.tokens = capacity
        self.stamp = time.monotonic()
        self.blocked_until = 0.0

    def wait(self, now: float) -> float:
        """Seconds until one message may go (0: now)."""
        self.tokens = min(self.capacity, self.tokens + (now - self.stamp) * self.rate)
        self.stamp = now
        if now < self.blocked_until:
            return self.blocked_until - now
        return 0.0 if self.tokens >= 1 else (1 - self.tokens) / self.rate

    def take(self) -> None:
        self.tokens -= 1


class _Sender(threading.Thread):
    """Delivers queued calls in priority order within the per-chat and global limits."""

    def __init__(
        self,
        api: TelegramApi,
        *,
        burst: int = 3,
        max_tries: int = 5,
        outbox: _Outbox | None = None,
        urgent_deadline_s: float = URGENT_DEADLINE_S,
        late_notice: Callable[[int | str, int, float], str] | None = None,
        retry_scale: float = 1.0,
    ) -> None:
        super().__init__(name="vq-telegram-sender", daemon=True)
        self.retry_scale = retry_scale  # tests shrink the backoff
        self.api = api
        self.burst = burst
        self.max_tries = max_tries
        self.outbox = outbox
        self.urgent_deadline_s = urgent_deadline_s
        self.late_notice = late_notice
        self._late: dict[int | str, list[float]] = {}
        self._heap: list[_Job] = []
        self._keys: dict[tuple[Any, ...], _Job] = {}
        self._cond = threading.Condition()
        self._seq = itertools.count()
        self._chats: dict[int | str, _Bucket] = {}
        self._global = _Bucket(30.0, 30.0)
        self._stop = False
        self.sent = 0
        self.failed = 0
        self.retried = 0

    def submit(self, job: _Job) -> None:
        if job.urgent and self.outbox is not None and job.outbox_id is None:
            job.outbox_id = secrets.token_hex(6)
            self.outbox.add(
                {
                    "id": job.outbox_id,
                    "chat": job.chat,
                    "params": job.params,
                    "created": job.created,
                }
            )
        with self._cond:
            if job.key is not None:
                old = self._keys.get(job.key)
                if old is not None:
                    if job.tries > 0:  # a retry of an older frame: the queued one is newer
                        if job.done is not None:
                            job.done(None, None)
                        return
                    # a newer frame of the same message replaces the old one
                    replaced = old.done
                    old.params, old.done = job.params, job.done
                    if replaced is not None:
                        replaced(None, None)
                    return
                self._keys[job.key] = job
            job.seq = next(self._seq)
            heapq.heappush(self._heap, job)
            self._cond.notify()

    def pending(self) -> int:
        with self._cond:
            return len(self._heap)

    def stop(self, drain_s: float = 5.0) -> None:
        deadline = time.monotonic() + drain_s
        while self.pending() and time.monotonic() < deadline:
            time.sleep(0.05)
        with self._cond:
            self._stop = True
            self._cond.notify_all()

    def _bucket(self, chat: int | str | None) -> _Bucket | None:
        if chat is None:
            return None
        bucket = self._chats.get(chat)
        if bucket is None:
            group = isinstance(chat, str) or chat < 0
            bucket = _Bucket(self.burst, 20 / 60 if group else 1.0)
            self._chats[chat] = bucket
        return bucket

    def run(self) -> None:
        while True:
            with self._cond:
                while not self._heap and not self._stop:
                    self._cond.wait()
                if self._stop and not self._heap:
                    return
                now = time.monotonic()
                # the first job (by priority) whose chat may send now; else sleep until one can
                best_wait, pick = None, None
                for job in heapq.nsmallest(64, self._heap):
                    bucket = self._bucket(job.chat)
                    wait = max(self._global.wait(now), bucket.wait(now) if bucket else 0.0)
                    if wait <= 0:
                        pick = job
                        break
                    if best_wait is None or wait < best_wait:
                        best_wait = wait
                if pick is None:
                    self._cond.wait(timeout=min(best_wait or 0.05, 1.0))
                    continue
                self._heap.remove(pick)
                heapq.heapify(self._heap)
                if pick.key is not None:
                    self._keys.pop(pick.key, None)
                bucket = self._bucket(pick.chat)
                if bucket is not None:
                    bucket.take()
                self._global.take()
            try:
                self._deliver(pick)
                self._flush_late()
            except Exception:  # never let one call stop every later message
                self.failed += 1
                log.exception("telegram %s: unexpected failure", pick.method)

    def _finish(self, job: _Job) -> None:
        if job.outbox_id is not None and self.outbox is not None:
            self.outbox.remove(job.outbox_id)

    def _deliver(self, job: _Job) -> None:
        result: Any = None
        try:
            result = self.api.call(job.method, job.params, files=job.files, timeout=30.0)
        except TelegramError as exc:
            if exc.code == 429 or exc.code == 0 or exc.code >= 500:
                job.tries += 1
                if job.urgent:
                    cap = _URGENT_BACKOFF_S
                    keep_trying = time.time() - job.created < self.urgent_deadline_s
                else:
                    cap = 30.0
                    keep_trying = job.tries < self.max_tries
                wait = (
                    exc.retry_after
                    if exc.retry_after is not None
                    else min(2**job.tries, cap) * self.retry_scale
                )
                if keep_trying:
                    self.retried += 1
                    bucket = self._bucket(job.chat)
                    with self._cond:
                        if bucket is not None:
                            bucket.blocked_until = time.monotonic() + wait
                        else:
                            self._global.blocked_until = time.monotonic() + wait
                    self.submit(job)
                    return
            error: TelegramError | None = exc
            if exc.code == 400 and "message is not modified" in exc.description:
                error = None  # an identical frame: nothing to do
            # the outbox entry goes before the counters move, so a reader that sees the count
            # also sees the outbox without the message
            self._finish(job)
            if error is not None:
                self.failed += 1
                log.warning("telegram %s to %s failed: %s", job.method, job.chat, exc)
            if job.done is not None:
                job.done(None, error)
            return
        self._finish(job)
        if job.urgent and job.chat is not None and (job.tries > 0 or job.replayed):
            self._late.setdefault(job.chat, []).append(time.time() - job.created)
        self.sent += 1
        if job.done is not None:
            job.done(result, None)

    def _flush_late(self) -> None:
        """One summary line per chat once the urgent queue is empty: how many alerts reached
        it late, and the longest delay."""
        if not self._late or self.late_notice is None:
            return
        with self._cond:
            if any(j.urgent for j in self._heap):
                return
        late, self._late = self._late, {}
        for chat, delays in late.items():
            text = self.late_notice(chat, len(delays), max(delays))
            self.submit(_Job(1, 0, "sendMessage", _text_params(chat, text, silent=True), chat))


class _Poller(threading.Thread):
    """``getUpdates`` long polling; ``on_updates`` gets each non-empty batch."""

    def __init__(
        self,
        api: TelegramApi,
        on_updates: Callable[[list[dict[str, Any]]], None],
        on_fatal: Callable[[str], None],
        *,
        timeout_s: int = 50,
        allowed: Sequence[str] = _UPDATES,
    ) -> None:
        super().__init__(name="vq-telegram-poller", daemon=True)
        self.api = api
        self.on_updates = on_updates
        self.on_fatal = on_fatal
        self.timeout_s = timeout_s
        self.allowed = list(allowed)
        self.offset: int | None = None
        self._stop_event = threading.Event()
        self.polls = 0
        self.errors = 0
        self.last_ok = 0.0  # wall time of the last answered poll

    def stop(self) -> None:
        self._stop_event.set()
        self.api.close()

    def run(self) -> None:
        backoff = 1.0
        while not self._stop_event.is_set():
            params: dict[str, Any] = {"timeout": self.timeout_s, "allowed_updates": self.allowed}
            if self.offset is not None:
                params["offset"] = self.offset
            try:
                updates = self.api.call("getUpdates", params, timeout=self.timeout_s + 15)
            except TelegramError as exc:
                if self._stop_event.is_set():
                    return
                self.errors += 1
                if exc.code in (401, 404):
                    self.on_fatal(f"the bot token was refused ({exc})")
                    return
                if exc.code == 409:
                    log.warning("getUpdates conflict (another poller or a webhook): %s", exc)
                wait = exc.retry_after or backoff
                backoff = min(backoff * 2, 30.0)
                self._stop_event.wait(wait * (0.8 + 0.4 * random.random()))
                continue
            backoff = 1.0
            self.polls += 1
            self.last_ok = time.time()
            if not isinstance(updates, list) or not updates:
                continue
            last = max(int(u.get("update_id", 0)) for u in updates)
            self.offset = last + 1
            self.on_updates(updates)


class _Watchdog(threading.Thread):
    """Alerts when the event loop stops calling :meth:`beat` for ``stall_s`` seconds, from
    outside the loop (a stalled loop cannot report itself), and again when it beats once more.

    ``on_stall(seconds, where)`` gets the seconds since the last beat and the frame the loop
    thread is in; ``on_recover(seconds)`` how long the loop was away.  The full stack of the
    loop thread goes to the log."""

    def __init__(
        self,
        loop_thread: int,
        stall_s: float,
        on_stall: Callable[[float, str], None],
        on_recover: Callable[[float], None],
        *,
        poll_s: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(name="vq-watchdog", daemon=True)
        self._loop_thread = loop_thread
        self._stall_s = stall_s
        self._on_stall = on_stall
        self._on_recover = on_recover
        self._poll_s = poll_s
        self._clock = clock
        self._stamp = clock()
        self._stop_event = threading.Event()
        self._stalled_since: float | None = None

    def beat(self) -> None:
        self._stamp = self._clock()

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        while not self._stop_event.wait(self._poll_s):
            stamp = self._stamp
            age = self._clock() - stamp
            if self._stalled_since is None:
                if age >= self._stall_s:
                    self._stalled_since = stamp
                    self._fire(self._on_stall, age, self._where())
            elif stamp != self._stalled_since:
                away = stamp - self._stalled_since
                self._stalled_since = None
                self._fire(self._on_recover, away)

    @staticmethod
    def _fire(callback: Callable[..., None], *args: Any) -> None:
        try:
            callback(*args)
        except Exception:  # the watchdog must outlive a failed notification
            log.exception("watchdog notification failed")

    def _where(self) -> str:
        frame = sys._current_frames().get(self._loop_thread)
        if frame is None:
            return "?"
        stack = traceback.format_stack(frame)
        log.error("event loop stalled; its thread is at:\n%s", "".join(stack))
        top = traceback.extract_stack(frame)[-1]
        return f"{Path(top.filename).name}:{top.lineno} in {top.name}"


def _text_params(
    chat: int | str,
    text: str,
    *,
    silent: bool = False,
    buttons: Sequence[Sequence[tuple[str, str]]] | None = None,
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "chat_id": chat,
        "text": text,
        "parse_mode": "HTML",
        "link_preview_options": {"is_disabled": True},
    }
    if silent:
        params["disable_notification"] = True
    if buttons:
        params["reply_markup"] = _keyboard(buttons)
    return params


class TelegramTransport:
    """The bot core's transport on Telegram: incoming updates on the asyncio loop, outgoing
    calls through the rate-limited sender.  ``token`` comes from the environment.

    ``outbox`` is a file that keeps urgent messages until Telegram took them (replayed at
    start); ``late_notice(chat, count, longest_s)`` words the line that says some of them
    arrived late."""

    name = "telegram"

    def __init__(
        self,
        token: str,
        *,
        api_base: str = "https://api.telegram.org",
        poll_timeout_s: int = 50,
        api_factory: Callable[[], TelegramApi] | None = None,
        drop_pending: bool = False,
        outbox: Path | None = None,
        late_notice: Callable[[int | str, int, float], str] | None = None,
    ) -> None:
        self.drop_pending = drop_pending
        self._outbox_path = outbox
        self._late_notice = late_notice
        self._watchdog: _Watchdog | None = None
        make = api_factory or (lambda: TelegramApi(token, api_base=api_base))
        self._make = make
        self._token = token
        self.poll_timeout_s = poll_timeout_s
        self._loop: asyncio.AbstractEventLoop | None = None
        self._sender: _Sender | None = None
        self._poller: _Poller | None = None
        self.me: dict[str, Any] = {}
        self.fatal: str | None = None
        self.started = 0.0

    # -- lifecycle -------------------------------------------------------------------------

    async def start(self, on_updates: Callable[[list[dict[str, Any]]], None]) -> dict[str, Any]:
        """Check the token (``getMe``), switch off any webhook so long polling works, start both
        threads.  Returns the bot's ``User`` object."""
        loop = asyncio.get_running_loop()
        self._loop = loop
        api = self._make()
        self.me = await asyncio.to_thread(api.call, "getMe")
        await asyncio.to_thread(
            api.call, "deleteWebhook", {"drop_pending_updates": self.drop_pending}
        )
        outbox = _Outbox(self._outbox_path) if self._outbox_path is not None else None
        self._sender = _Sender(api, outbox=outbox, late_notice=self._late_notice)
        self._sender.start()
        for item in outbox.items() if outbox is not None else []:
            params = item.get("params")
            if isinstance(params, dict) and item.get("chat") is not None:
                self._sender.submit(
                    _Job(
                        0,
                        0,
                        "sendMessage",
                        params,
                        item["chat"],
                        urgent=True,
                        created=float(item.get("created") or time.time()),
                        outbox_id=item["id"],
                        replayed=True,
                    )
                )

        def deliver(batch: list[dict[str, Any]]) -> None:
            loop.call_soon_threadsafe(on_updates, batch)

        def fatal(message: str) -> None:
            self.fatal = message
            loop.call_soon_threadsafe(on_updates, [])

        self._poller = _Poller(self._make(), deliver, fatal, timeout_s=self.poll_timeout_s)
        self._poller.start()
        self.started = time.time()
        log.info("telegram: connected as @%s", self.me.get("username"))
        return self.me

    def start_watchdog(
        self,
        stall_s: float,
        chats: Sequence[int | str],
        stalled_text: Callable[[float, str], str],
        recovered_text: Callable[[float], str],
        *,
        poll_s: float = 1.0,
    ) -> None:
        """Start the watchdog thread (call it on the event loop's thread, after
        :meth:`start`); the loop must then call :meth:`beat` more often than ``stall_s``."""

        def tell(text: str) -> None:
            for chat in chats:
                self.notify_urgent(chat, text)

        self._watchdog = _Watchdog(
            threading.get_ident(),
            stall_s,
            lambda age, where: tell(stalled_text(age, where)),
            lambda away: tell(recovered_text(away)),
            poll_s=poll_s,
        )
        self._watchdog.start()

    def beat(self) -> None:
        """The event loop is alive (feeds the watchdog)."""
        if self._watchdog is not None:
            self._watchdog.beat()

    def notify_urgent(self, chat: int | str, text: str) -> None:
        """Queue an urgent message from any thread, without a future to wait on."""
        assert self._sender is not None, "transport not started"
        self._sender.submit(_Job(0, 0, "sendMessage", _text_params(chat, text), chat, urgent=True))

    async def close(self) -> None:
        if self._watchdog is not None:
            self._watchdog.stop()
        if self._poller is not None:
            self._poller.stop()
            if self._poller.offset is not None:
                await asyncio.to_thread(_confirm, self._make(), self._poller.offset)
        if self._sender is not None:
            await asyncio.to_thread(self._sender.stop)

    def stats(self) -> dict[str, float]:
        """Message counters, plus ``started`` and ``last_poll`` (wall-clock seconds; 0 before
        the first answer) for health checks."""
        s, p = self._sender, self._poller
        return {
            "started": self.started,
            "last_poll": p.last_ok if p else 0.0,
            "sent": s.sent if s else 0,
            "failed": s.failed if s else 0,
            "retried": s.retried if s else 0,
            "queued": s.pending() if s else 0,
            "polls": p.polls if p else 0,
            "poll_errors": p.errors if p else 0,
        }

    # -- outgoing ----------------------------------------------------------------------------

    def _queue(
        self,
        method: str,
        params: dict[str, Any],
        chat: int | str | None,
        *,
        priority: int = 5,
        files: Mapping[str, tuple[str, bytes, str]] | None = None,
        key: tuple[Any, ...] | None = None,
        urgent: bool = False,
    ) -> asyncio.Future[Any]:
        assert self._loop is not None and self._sender is not None, "transport not started"
        loop = self._loop
        future: asyncio.Future[Any] = loop.create_future()

        def done(result: Any, error: TelegramError | None) -> None:
            def settle() -> None:
                if future.done():
                    return
                if error is not None:
                    future.set_exception(error)
                else:
                    future.set_result(result)

            loop.call_soon_threadsafe(settle)

        self._sender.submit(
            _Job(priority, 0, method, params, chat, done, files=files, key=key, urgent=urgent)
        )
        future.add_done_callback(_quiet)
        return future

    def send(
        self,
        chat: int | str,
        text: str,
        *,
        buttons: Sequence[Sequence[tuple[str, str]]] | None = None,
        silent: bool = False,
        urgent: bool = False,
    ) -> asyncio.Future[Any]:
        """``sendMessage`` with HTML formatting; ``buttons`` are rows of (label, callback data).
        The future resolves to the sent ``Message``."""
        params = _text_params(chat, text, silent=silent, buttons=buttons)
        return self._queue("sendMessage", params, chat, priority=0 if urgent else 5, urgent=urgent)

    def edit(
        self,
        chat: int | str,
        message_id: int,
        text: str,
        *,
        buttons: Sequence[Sequence[tuple[str, str]]] | None = None,
    ) -> asyncio.Future[Any]:
        """``editMessageText``; pending edits of the same message collapse to the newest."""
        params: dict[str, Any] = {
            "chat_id": chat,
            "message_id": message_id,
            "text": text,
            "parse_mode": "HTML",
            "link_preview_options": {"is_disabled": True},
        }
        if buttons is not None:
            params["reply_markup"] = _keyboard(buttons)
        return self._queue(
            "editMessageText", params, chat, priority=7, key=("edit", chat, message_id)
        )

    def answer(self, callback_id: str, text: str = "", *, alert: bool = False) -> None:
        params: dict[str, Any] = {"callback_query_id": callback_id}
        if text:
            params["text"] = text[:200]
        if alert:
            params["show_alert"] = True
        self._queue("answerCallbackQuery", params, None, priority=1)

    def send_file(
        self,
        chat: int | str,
        name: str,
        data: bytes,
        *,
        caption: str = "",
        photo: bool = False,
        silent: bool = False,
    ) -> asyncio.Future[Any]:
        """``sendPhoto`` (``photo=True``, a PNG) or ``sendDocument`` as multipart upload."""
        params: dict[str, Any] = {"chat_id": str(chat)}
        if caption:
            params["caption"] = caption[:1024]
            params["parse_mode"] = "HTML"
        if silent:
            params["disable_notification"] = "true"
        field_name = "photo" if photo else "document"
        ctype = "image/png" if photo else _content_type(name)
        return self._queue(
            "sendPhoto" if photo else "sendDocument",
            params,
            chat,
            files={field_name: (name, data, ctype)},
        )

    def set_commands(self, commands: Iterable[tuple[str, str]]) -> asyncio.Future[Any]:
        """``setMyCommands``: the menu Telegram shows next to the input field."""
        items = [{"command": c, "description": d[:256]} for c, d in commands]
        return self._queue("setMyCommands", {"commands": items}, None, priority=9)


def _confirm(api: TelegramApi, offset: int) -> None:
    """Tell Telegram that every update before ``offset`` was handled.  Telegram confirms
    updates only when the next ``getUpdates`` asks for a higher offset, so without this call
    the last batch before a stop would be delivered again (and run twice) after a restart."""
    try:
        api.call("getUpdates", {"offset": offset, "timeout": 0, "limit": 1}, timeout=5.0)
    except TelegramError as exc:
        log.warning("could not confirm the last updates: %s", exc)
    finally:
        api.close()


def _keyboard(rows: Sequence[Sequence[tuple[str, str]]]) -> dict[str, Any]:
    out = []
    for row in rows:
        line = []
        for label, data in row:
            if not 1 <= len(data.encode()) <= 64:
                raise ValueError("callback data must be 1-64 bytes")
            line.append({"text": label, "callback_data": data})
        out.append(line)
    return {"inline_keyboard": out}


def _content_type(name: str) -> str:
    lower = name.lower()
    for suffix, ctype in (
        (".html", "text/html"),
        (".json", "application/json"),
        (".md", "text/markdown"),
        (".csv", "text/csv"),
        (".png", "image/png"),
        (".txt", "text/plain"),
    ):
        if lower.endswith(suffix):
            return ctype
    return "application/octet-stream"


def _quiet(future: asyncio.Future[Any]) -> None:
    """Mark a fire-and-forget future's exception as retrieved (the sender already logged it)."""
    if not future.cancelled():
        future.exception()
