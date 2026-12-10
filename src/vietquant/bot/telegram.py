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
  same message are merged, so a dashboard never queues stale frames.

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
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any
from urllib import parse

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
_LOOPBACK = {"127.0.0.1", "localhost", "::1"}
_UPDATES = ("message", "callback_query")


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
            parts.scheme == "https" or (parts.scheme == "http" and parts.hostname in _LOOPBACK)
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

    def __init__(self, api: TelegramApi, *, burst: int = 3, max_tries: int = 5) -> None:
        super().__init__(name="vq-telegram-sender", daemon=True)
        self.api = api
        self.burst = burst
        self.max_tries = max_tries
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
        with self._cond:
            if job.key is not None:
                old = self._keys.get(job.key)
                if old is not None:  # a newer frame of the same message replaces the old one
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
            except Exception:  # never let one call stop every later message
                self.failed += 1
                log.exception("telegram %s: unexpected failure", pick.method)

    def _deliver(self, job: _Job) -> None:
        result: Any = None
        try:
            result = self.api.call(job.method, job.params, files=job.files, timeout=30.0)
        except TelegramError as exc:
            if exc.code == 429 or exc.code == 0 or exc.code >= 500:
                job.tries += 1
                wait = exc.retry_after if exc.retry_after is not None else min(2**job.tries, 30)
                if job.tries < self.max_tries:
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
            else:
                self.failed += 1
                log.warning("telegram %s to %s failed: %s", job.method, job.chat, exc)
            if job.done is not None:
                job.done(None, error)
            return
        self.sent += 1
        if job.done is not None:
            job.done(result, None)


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


class TelegramTransport:
    """The bot core's transport on Telegram: incoming updates on the asyncio loop, outgoing
    calls through the rate-limited sender.  ``token`` comes from the environment."""

    name = "telegram"

    def __init__(
        self,
        token: str,
        *,
        api_base: str = "https://api.telegram.org",
        poll_timeout_s: int = 50,
        api_factory: Callable[[], TelegramApi] | None = None,
        drop_pending: bool = False,
    ) -> None:
        self.drop_pending = drop_pending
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
        self._sender = _Sender(api)
        self._sender.start()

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

    async def close(self) -> None:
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

        self._sender.submit(_Job(priority, 0, method, params, chat, done, files=files, key=key))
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
        return self._queue("sendMessage", params, chat, priority=0 if urgent else 5)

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
