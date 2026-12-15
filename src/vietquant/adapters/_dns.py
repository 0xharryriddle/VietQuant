"""Reuse the last good DNS answer while the resolver fails, for processes that run for days.

A long-running process keeps its open connections through a DNS outage but cannot open new
ones: a websocket that drops cannot reconnect and an alert cannot be sent.  Docker Desktop's
resolver, for one, can stop answering for hours after the host sleeps or changes networks
while established connections keep working.

:func:`install` wraps :func:`socket.getaddrinfo` for the whole process.  Each successful answer
is remembered per query (at most 256 queries, least recently answered forgotten first).  When a
query that was answered before fails with a temporary resolver error (``EAI_AGAIN``, or
``EAI_FAIL``), the remembered answer is returned and a warning is logged, at most once per host
every ``warn_every_s``.  A name the resolver says does not exist, and a query never answered,
raise as before.  TLS still checks the host name, so an address that has moved fails the
handshake rather than reaching another server.

Only applications install it (the chat bot does): it changes name resolution for the whole
process.
"""

from __future__ import annotations

import logging
import socket
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

__all__ = ["install", "uninstall"]

log = logging.getLogger("vietquant.adapters.dns")

_MAX_ANSWERS = 256
_lock = threading.Lock()
_answers: OrderedDict[tuple[Any, ...], list[Any]] = OrderedDict()
_warned: dict[Any, float] = {}
_original: Callable[..., list[Any]] | None = None


def _temporary(exc: socket.gaierror) -> bool:
    return exc.errno in (socket.EAI_AGAIN, socket.EAI_FAIL)


def install(*, warn_every_s: float = 300.0) -> bool:
    """Wrap :func:`socket.getaddrinfo` (see the module docstring).  Returns ``False`` when it
    is already installed."""
    global _original
    with _lock:
        if _original is not None:
            return False
        resolve = _original = socket.getaddrinfo

    def getaddrinfo(host: Any, port: Any, *args: Any, **kwargs: Any) -> list[Any]:
        key = (host, port, args, tuple(sorted(kwargs.items())))
        try:
            answer = resolve(host, port, *args, **kwargs)
        except socket.gaierror as exc:
            if not _temporary(exc):
                raise
            with _lock:
                last = _answers.get(key)
                if last is None:
                    raise
                now = time.monotonic()
                warn = now - _warned.get(host, -warn_every_s) >= warn_every_s
                if warn:
                    _warned[host] = now
            if warn:
                log.warning(
                    "DNS lookup of %s failed (%s); connecting to its last known address",
                    host,
                    exc.strerror or exc,
                )
            return list(last)
        with _lock:
            _answers[key] = list(answer)
            _answers.move_to_end(key)
            while len(_answers) > _MAX_ANSWERS:
                _answers.popitem(last=False)
        return answer

    socket.getaddrinfo = getaddrinfo
    return True


def uninstall() -> None:
    """Restore :func:`socket.getaddrinfo` and forget the remembered answers."""
    global _original
    with _lock:
        if _original is not None:
            socket.getaddrinfo = _original
            _original = None
        _answers.clear()
        _warned.clear()
