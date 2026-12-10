"""Notifications: fills, protection locks, errors and kill-switch events to a webhook or Telegram.

Modelled on freqtrade's webhook and Telegram notifications (noise matrix ``on`` / ``silent`` /
``off`` per event; https://www.freqtrade.io/en/stable/telegram-usage/).  Stdlib only
(:mod:`urllib`); nothing is sent unless a channel is configured *and* its secrets are present in
the environment.

Secrets never appear in configuration or logs: a channel config names environment variables
(``url_env``, ``token_env``, ``chat_id_env``, ``secret_env``) and values are read when the notifier
is built.  Every log line and every returned error text passes through :func:`redact`, which
replaces each known secret value (and the bot token wherever it occurs in a URL) with ``***``.
Cleartext ``http://`` is accepted only for loopback hosts (local test servers); anything else must
be ``https://``.

Pieces:

* :class:`NotifyEvent` -- kind (``fill``, ``lock``, ``error``, ``reject``, ``kill_switch`` or your
  own), timestamp, fields; builders :meth:`NotifyEvent.from_fill` and
  :meth:`NotifyEvent.from_lock`.
* :class:`WebhookNotifier` -- generic JSON POST ``{"event", "text", "time", "silent", "data"}``,
  HMAC-SHA256 signed in ``X-VQ-Signature`` when ``secret_env`` is set.
* :class:`TelegramNotifier` -- Bot API ``sendMessage`` (outbound only: no long-poll commands).
* :class:`RateLimiter` -- at most ``limit`` messages per ``window_s``; suppressed messages are
  counted and reported on the next delivered one.
* :class:`NotificationManager` -- noise matrix, templates, rate limit, optional background
  delivery thread; ``NotificationManager.from_config(config)`` is the node integration point.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import queue
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from http.client import HTTPException
from typing import Any, Protocol
from urllib import error, parse, request

from vietquant.core.domain import Fill, from_ns

log = logging.getLogger("vietquant.notify")

MODES = ("on", "silent", "off")
DEFAULT_TEMPLATES = {
    "fill": "Fill {symbol} {side} {quantity} @ {price} (order {order_id})",
    "lock": "Trading lock [{protection}] {symbol}: {reason} until {until}",
    "error": "Error in {component}: {message}",
    "reject": "Order rejected {symbol}: {reason}",
    "kill_switch": "KILL SWITCH armed: {reason}",
}
_LOOPBACK = {"127.0.0.1", "localhost", "::1"}


def redact(text: str, secrets: Sequence[str]) -> str:
    """Replace every non-empty secret in ``text`` with ``***`` (longest first)."""
    for secret in sorted((s for s in secrets if s), key=len, reverse=True):
        text = text.replace(secret, "***")
    return text


class _Defaults(dict):
    def __missing__(self, key: str) -> str:
        return "?"


@dataclass(frozen=True, slots=True)
class NotifyEvent:
    """Something worth telling the operator.  ``reason`` (optional field) selects per-reason
    noise settings such as ``fill.stop_loss``."""

    kind: str
    ts_ns: int = 0
    fields: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_fill(cls, fill: Fill, *, reason: str = "") -> NotifyEvent:
        return cls(
            "fill",
            fill.ts_ns,
            {
                "symbol": fill.symbol,
                "side": fill.side.value,
                "quantity": str(fill.quantity),
                "price": str(fill.price),
                "fee": str(fill.fee),
                "order_id": fill.order_id,
                "reason": reason,
            },
        )

    @classmethod
    def from_lock(cls, lock: Any) -> NotifyEvent:
        """From a :class:`~vietquant.runtime.protections.Lock`."""
        return cls(
            "lock",
            lock.start_ns,
            {
                "protection": lock.protection,
                "symbol": lock.symbol or "*",
                "side": lock.side or "*",
                "reason": lock.reason,
                "until": from_ns(lock.until_ns).isoformat(),
            },
        )


class Notifier(Protocol):
    """A delivery channel.  ``send`` returns whether the message was accepted."""

    name: str
    enabled: bool

    def send(self, text: str, event: NotifyEvent, *, silent: bool = False) -> bool: ...


def _check_url(url: str, what: str) -> str:
    parts = parse.urlsplit(url)
    if parts.scheme == "https" and parts.hostname:
        return url
    if parts.scheme == "http" and parts.hostname in _LOOPBACK:
        return url
    raise ValueError(f"{what} must be https:// (http:// only for loopback hosts)")


class _NoRedirect(request.HTTPRedirectHandler):
    """A channel URL is vetted by :func:`_check_url` (https, or loopback http); following a
    redirect would deliver the message and its signature to a URL nobody vetted (``http://``
    included)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        raise error.HTTPError(req.full_url, code, f"redirect refused ({code})", headers, fp)


_OPENER = request.build_opener(_NoRedirect)


def _post(url: str, body: dict[str, Any], headers: Mapping[str, str], timeout: float) -> int:
    data = json.dumps(body, sort_keys=True, allow_nan=False).encode()
    req = request.Request(
        url, data=data, method="POST", headers={"Content-Type": "application/json", **headers}
    )
    with _OPENER.open(req, timeout=timeout) as response:  # scheme checked above
        return response.status


def _url_secrets(url: str) -> list[str]:
    """The URL and the parts of it that carry a credential (path, query, user info); an error
    message may quote only a part of the URL, for example ``InvalidURL`` quotes the path."""
    parts = parse.urlsplit(url)
    pieces = [url, parts.path, parts.query, parts.username or "", parts.password or ""]
    return [p for p in pieces if len(p) > 1]


class _Channel:
    """Shared plumbing: secrets, redacted failure logging."""

    name = "channel"
    enabled = False

    def __init__(self, timeout: float) -> None:
        if not (isinstance(timeout, int | float) and 0 < timeout <= 120):
            raise ValueError("timeout must be in (0, 120] seconds")
        self.timeout = float(timeout)
        self._secrets: list[str] = []
        self._quoted: list[str] = []  # URL parts an error message may quote on their own
        self.last_error = ""

    def _fail(self, exc: BaseException) -> bool:
        detail = redact(f"{type(exc).__name__}: {exc}", [*self._secrets, *self._quoted])
        self.last_error = detail
        log.warning("notify channel %s failed: %s", self.name, detail)
        return False


class WebhookNotifier(_Channel):
    """POST ``{"event", "text", "time", "silent", "data"}`` as JSON to the URL held in the
    environment variable ``url_env``.  With ``secret_env`` the body is signed:
    ``X-VQ-Signature: sha256=<hex HMAC of the body>``.  Zalo, Slack-style and other chat
    gateways that accept a JSON webhook can reuse it."""

    def __init__(
        self,
        url_env: str,
        *,
        secret_env: str | None = None,
        name: str = "webhook",
        timeout: float = 5.0,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(timeout)
        env = os.environ if environ is None else environ
        self.name = name
        url = env.get(url_env, "")
        secret = env.get(secret_env, "") if secret_env else ""
        self.enabled = bool(url)
        self._url = _check_url(url, f"{url_env}") if url else ""
        self._key = secret.encode()
        self._secrets = [s for s in (url, secret) if s]
        self._quoted = _url_secrets(url)

    def _clean(self, value: Any) -> Any:
        value = _plain(value)
        return redact(value, self._secrets) if isinstance(value, str) else value

    def send(self, text: str, event: NotifyEvent, *, silent: bool = False) -> bool:
        if not self.enabled:
            return False
        body = {
            "event": event.kind,
            "text": redact(text, self._secrets),
            "time": from_ns(event.ts_ns).isoformat() if event.ts_ns else None,
            "silent": silent,
            "data": {k: self._clean(v) for k, v in event.fields.items()},
        }
        headers: dict[str, str] = {}
        if self._key:
            raw = json.dumps(body, sort_keys=True, allow_nan=False).encode()
            headers["X-VQ-Signature"] = (
                "sha256=" + hmac.new(self._key, raw, hashlib.sha256).hexdigest()
            )
        try:
            return 200 <= _post(self._url, body, headers, self.timeout) < 300
        except (error.URLError, OSError, ValueError, HTTPException) as exc:
            return self._fail(exc)


class TelegramNotifier(_Channel):
    """Telegram Bot API ``sendMessage`` to the chat in ``chat_id_env`` using the bot token in
    ``token_env``.  ``silent`` maps to ``disable_notification``.  ``api_base`` is overridable for
    tests; the token is part of the request path and is redacted from every log and error."""

    def __init__(
        self,
        token_env: str = "VQ_TELEGRAM_TOKEN",
        chat_id_env: str = "VQ_TELEGRAM_CHAT_ID",
        *,
        api_base: str = "https://api.telegram.org",
        name: str = "telegram",
        timeout: float = 5.0,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(timeout)
        env = os.environ if environ is None else environ
        self.name = name
        token, chat = env.get(token_env, ""), env.get(chat_id_env, "")
        self.enabled = bool(token and chat)
        self._chat = chat
        self._url = (
            _check_url(api_base.rstrip("/"), "api_base") + f"/bot{token}/sendMessage"
            if self.enabled
            else ""
        )
        self._secrets = [s for s in (token, chat) if s]

    def send(self, text: str, event: NotifyEvent, *, silent: bool = False) -> bool:
        if not self.enabled:
            return False
        body = {
            "chat_id": self._chat,
            "text": redact(text, self._secrets),
            "disable_notification": silent,
        }
        try:
            return 200 <= _post(self._url, body, {}, self.timeout) < 300
        except (error.URLError, OSError, ValueError, HTTPException) as exc:
            return self._fail(exc)


def _plain(value: Any) -> Any:
    return value if isinstance(value, str | int | float | bool | type(None)) else str(value)


class RateLimiter:
    """At most ``limit`` messages in any ``window_s`` seconds (sliding window)."""

    def __init__(
        self, limit: int = 20, window_s: float = 60.0, clock: Callable[[], float] = time.monotonic
    ) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        if not (isinstance(window_s, int | float) and window_s > 0):
            raise ValueError("window_s must be positive")
        self.limit, self.window_s, self._clock = limit, float(window_s), clock
        self._times: deque[float] = deque()
        self.suppressed = 0

    def allow(self) -> bool:
        now = self._clock()
        while self._times and now - self._times[0] >= self.window_s:
            self._times.popleft()
        if len(self._times) >= self.limit:
            self.suppressed += 1
            return False
        self._times.append(now)
        return True


class NotificationManager:
    """Noise matrix + templates + rate limit in front of one or more channels.

    ``settings`` maps an event kind, or ``"<kind>.<reason>"`` for events whose ``reason`` field is
    set, to ``"on"``, ``"silent"`` (delivered without a notification sound) or ``"off"``; the
    most specific key wins, missing keys mean ``"on"``.  Kinds in ``bypass_rate_limit`` (default
    ``kill_switch``) are never suppressed.  ``notify`` never raises: failures are logged
    (redacted) and returned as a count of channels that accepted the message.

    With ``background=True`` delivery runs on a daemon thread; call :meth:`flush` to wait for the
    queue and :meth:`close` to stop it."""

    def __init__(
        self,
        channels: Sequence[Notifier] = (),
        *,
        settings: Mapping[str, str] | None = None,
        templates: Mapping[str, str] | None = None,
        rate_limiter: RateLimiter | None = None,
        bypass_rate_limit: Sequence[str] = ("kill_switch",),
        background: bool = False,
    ) -> None:
        self.channels = tuple(channels)
        self.settings = dict(settings or {})
        for key, mode in self.settings.items():
            if mode not in MODES:
                raise ValueError(f"notification setting {key!r} must be one of {MODES}")
        self.templates = {**DEFAULT_TEMPLATES, **(templates or {})}
        for kind, template in self.templates.items():
            try:
                template.format_map(_Defaults())
            except (KeyError, IndexError, ValueError):
                raise ValueError(f"invalid template for {kind!r}") from None
        self.rate_limiter = rate_limiter or RateLimiter()
        self.bypass = frozenset(bypass_rate_limit)
        self.sent = 0
        self._queue: queue.Queue[tuple[str, NotifyEvent, bool] | None] | None = None
        self._thread: threading.Thread | None = None
        if background:
            self._queue = queue.Queue()
            self._thread = threading.Thread(target=self._worker, name="vq-notify", daemon=True)
            self._thread.start()

    @property
    def enabled(self) -> bool:
        return any(c.enabled for c in self.channels)

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any] | None,
        *,
        environ: Mapping[str, str] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> NotificationManager:
        """Build from the node config's ``"notify"`` object; ``None``/``{}`` gives a disabled
        manager.  Keys: ``channels`` (list of ``{"type": "webhook", "url_env", "secret_env",
        "name", "timeout"}`` or ``{"type": "telegram", "token_env", "chat_id_env", "api_base",
        "name", "timeout"}``), ``settings``, ``templates``, ``rate_limit`` (``{"limit",
        "window_s"}``), ``bypass_rate_limit``, ``background``.  Unknown keys raise."""
        if not config:
            return cls()
        allowed = {
            "channels",
            "settings",
            "templates",
            "rate_limit",
            "bypass_rate_limit",
            "background",
        }
        extra = sorted(set(config) - allowed)
        if extra:
            raise ValueError(f"unknown notify keys: {', '.join(extra)}")
        channels: list[Notifier] = []
        for spec in config.get("channels", []):
            spec = dict(spec)
            kind = spec.pop("type", None)
            try:
                if kind == "webhook":
                    channels.append(WebhookNotifier(environ=environ, **spec))
                elif kind == "telegram":
                    channels.append(TelegramNotifier(environ=environ, **spec))
                else:
                    raise ValueError(f"unknown notify channel type {kind!r}")
            except TypeError as exc:
                raise ValueError(f"invalid notify channel {kind!r}: {exc}") from None
        limit = config.get("rate_limit", {})
        return cls(
            channels,
            settings=config.get("settings"),
            templates=config.get("templates"),
            rate_limiter=RateLimiter(clock=clock, **limit),
            bypass_rate_limit=config.get("bypass_rate_limit", ("kill_switch",)),
            background=bool(config.get("background", False)),
        )

    def mode(self, event: NotifyEvent) -> str:
        reason = str(event.fields.get("reason", ""))
        if reason and f"{event.kind}.{reason}" in self.settings:
            return self.settings[f"{event.kind}.{reason}"]
        return self.settings.get(event.kind, "on")

    def render(self, event: NotifyEvent) -> str:
        template = self.templates.get(event.kind)
        if template is None:
            template = event.kind + ": " + ", ".join(f"{k}={{{k}}}" for k in sorted(event.fields))
        return template.format_map(_Defaults({k: _plain(v) for k, v in event.fields.items()}))

    def notify(self, event: NotifyEvent | str, **fields: Any) -> int:
        """Deliver ``event`` (or ``kind`` + ``fields``); returns how many channels accepted it."""
        if isinstance(event, str):
            event = NotifyEvent(event, int(fields.pop("ts_ns", 0)), fields)
        if not self.enabled:
            return 0
        mode = self.mode(event)
        if mode == "off":
            return 0
        if event.kind not in self.bypass and not self.rate_limiter.allow():
            return 0
        text = self.render(event)
        if self.rate_limiter.suppressed:
            text += f" ({self.rate_limiter.suppressed} earlier messages suppressed)"
            self.rate_limiter.suppressed = 0
        if self._queue is not None:
            self._queue.put((text, event, mode == "silent"))
            return 0
        return self._deliver(text, event, mode == "silent")

    def _deliver(self, text: str, event: NotifyEvent, silent: bool) -> int:
        accepted = 0
        for channel in self.channels:
            try:
                ok = channel.enabled and channel.send(text, event, silent=silent)
            except Exception as exc:  # a notifier must never break trading
                log.warning("notify channel %s raised %s", channel.name, type(exc).__name__)
                ok = False
            accepted += bool(ok)
        self.sent += accepted
        return accepted

    def _worker(self) -> None:
        assert self._queue is not None
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                self._deliver(*item)
            finally:
                self._queue.task_done()

    def flush(self) -> None:
        """Wait until queued messages were delivered (background mode)."""
        if self._queue is not None:
            self._queue.join()

    def close(self) -> None:
        if self._queue is not None and self._thread is not None:
            self._queue.put(None)
            self._thread.join(timeout=10)
            self._queue = self._thread = None


__all__ = [
    "DEFAULT_TEMPLATES",
    "NotificationManager",
    "Notifier",
    "NotifyEvent",
    "RateLimiter",
    "TelegramNotifier",
    "WebhookNotifier",
    "redact",
]
