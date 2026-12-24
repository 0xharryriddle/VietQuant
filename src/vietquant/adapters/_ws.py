"""Reconnecting WebSocket reader shared by streaming adapters (needs the ``[live]`` extra).

``stream_messages`` connects, sends the subscription messages, and yields decoded messages
forever, reconnecting with capped exponential backoff.  After every reconnect it yields
:data:`RECONNECTED` so the adapter can emit a ``LogEvent`` and resynchronise order books;
gaps are never papered over.  The backoff restarts only once a connection has delivered a
message: a server that accepts and then closes at once (cleanly or not) is retried with growing,
jittered delays, never in a tight loop.
"""

from __future__ import annotations

import asyncio
import json
import random
from collections.abc import AsyncGenerator, Callable, Sequence
from typing import Any
from urllib.parse import urlsplit

from vietquant.adapters.base import AdapterError
from vietquant.distribution import extra_install_command

RECONNECTED = object()
_STABLE_S = 30.0  # a connection that lived this long counts as working even when it was quiet


def _websockets() -> Any:
    try:
        import websockets
        import websockets.exceptions  # not loaded by the package's lazy top-level import
    except ImportError:  # pragma: no cover - exercised without the extra
        raise AdapterError(
            f"streaming needs the live extra: {extra_install_command('live')}"
        ) from None
    return websockets


def decode_json(raw: str | bytes) -> Any:
    return json.loads(raw)


def decode_msgpack(raw: str | bytes) -> Any:
    try:
        import msgpack
    except ImportError:  # pragma: no cover
        raise AdapterError("msgpack streams need the live extra") from None
    if isinstance(raw, str):
        raw = raw.encode()
    return msgpack.unpackb(raw, raw=False)


async def stream_messages(
    url: str,
    subscribe: Sequence[Any] = (),
    *,
    decode: Callable[[str | bytes], Any] = decode_json,
    encode: Callable[[Any], str | bytes] = json.dumps,
    headers: dict[str, str] | None = None,
    ping_interval: float | None = 20.0,
    max_backoff: float = 30.0,
    max_reconnects: int | None = None,
    on_connect: Callable[[Any], Any] | None = None,
    label: str | None = None,
) -> AsyncGenerator[Any, None]:
    """Yield decoded messages (and ``RECONNECTED`` markers) until cancelled.

    ``on_connect(websocket)`` may be a coroutine that authenticates before subscribing.
    ``max_reconnects`` bounds retries (``None`` = forever); exhausting it raises AdapterError.
    ``label`` names the stream in that error text; the default is the URL's scheme and host,
    because a URL path can hold a secret (a Binance ``listenKey``).
    """
    websockets = _websockets()
    if label is None:
        parts = urlsplit(url)
        label = f"{parts.scheme}://{parts.netloc}"
    attempt = 0
    first = True
    clock = asyncio.get_running_loop().time
    while True:
        started = clock()
        delivered = False
        reason: object = "the server closed the connection before sending anything"
        try:
            async with websockets.connect(
                url,
                additional_headers=headers,
                ping_interval=ping_interval,
                max_size=2**24,
                close_timeout=2,
            ) as ws:
                if on_connect is not None:
                    result = on_connect(ws)
                    if asyncio.iscoroutine(result):
                        await result
                for message in subscribe:
                    await ws.send(encode(message))
                if not first:
                    yield RECONNECTED
                first = False
                async for raw in ws:
                    if not delivered:  # a connection that carried data ends the backoff
                        delivered = True
                        attempt = 0
                    yield decode(raw)
        except asyncio.CancelledError:
            raise
        except (OSError, websockets.exceptions.WebSocketException) as exc:
            reason = exc
        else:
            if delivered or clock() - started >= _STABLE_S:
                attempt = 0
                continue  # a clean close of a connection that worked: reconnect at once
        if clock() - started >= _STABLE_S:  # a quiet but long-lived connection (user data)
            attempt = 0
        attempt += 1
        if max_reconnects is not None and attempt > max_reconnects:
            raise AdapterError(f"websocket {label} failed after {attempt - 1} retries: {reason}")
        await asyncio.sleep(_backoff(attempt, max_backoff))


def _backoff(attempt: int, cap: float) -> float:
    """Capped exponential delay with jitter (50-100 % of the nominal delay)."""
    return min(cap, 0.5 * 2 ** min(attempt, 10)) * random.uniform(0.5, 1.0)
