"""Reconnecting WebSocket reader shared by streaming adapters (needs the ``[live]`` extra).

``stream_messages`` connects, sends the subscription messages, and yields decoded messages
forever, reconnecting with capped exponential backoff.  After every reconnect it yields
:data:`RECONNECTED` so the adapter can emit a ``LogEvent`` and resynchronise order books;
gaps are never papered over.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any

from vietquant.adapters.base import AdapterError

RECONNECTED = object()


def _websockets() -> Any:
    try:
        import websockets
        import websockets.exceptions  # not loaded by the package's lazy top-level import
    except ImportError:  # pragma: no cover - exercised without the extra
        raise AdapterError(
            "streaming needs the live extra: pip install 'vietquant[live]'"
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
) -> AsyncIterator[Any]:
    """Yield decoded messages (and ``RECONNECTED`` markers) until cancelled.

    ``on_connect(websocket)`` may be a coroutine that authenticates before subscribing.
    ``max_reconnects`` bounds retries (``None`` = forever); exhausting it raises AdapterError.
    """
    websockets = _websockets()
    attempt = 0
    first = True
    while True:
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
                attempt = 0
                async for raw in ws:
                    yield decode(raw)
        except asyncio.CancelledError:
            raise
        except (OSError, websockets.exceptions.WebSocketException) as exc:
            attempt += 1
            if max_reconnects is not None and attempt > max_reconnects:
                raise AdapterError(
                    f"websocket {url} failed after {attempt - 1} retries: {exc}"
                ) from None
            await asyncio.sleep(min(max_backoff, 0.5 * 2 ** min(attempt, 10)))
