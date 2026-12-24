"""Helpers shared by the global equity / FX / macro adapters (stdlib only).

Timestamps are parsed with integer arithmetic so nanosecond RFC 3339 strings stay exact;
JSON numbers are parsed as ``Decimal`` so prices never pass through binary floats.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator, Callable, Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from typing import Any

from vietquant.adapters._http import InvalidResponse, TransportError
from vietquant.adapters.base import AdapterError
from vietquant.runtime.clock import wall_ns
from vietquant.runtime.events import Event
from vietquant.tables import Table

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_RFC3339 = re.compile(
    r"^(\d{4})-(\d\d)-(\d\d)[Tt ](\d\d):(\d\d):(\d\d)(?:\.(\d{1,9}))?(Z|z|[+-]\d\d:\d\d)$"
)
_HTTP_STATUS = re.compile(r"failed with HTTP (\d{3})(?:: (.*))?$", re.S)

#: Canonical interval names accepted by every adapter's ``bars`` -> seconds.
INTERVAL_SECONDS: dict[str, int] = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "30m": 1800,
    "1h": 3600,
    "4h": 14400,
    "1d": 86400,
    "1w": 604800,
}
BAR_COLUMNS = ("symbol", "ts", "open", "high", "low", "close", "volume")


def now_ns() -> int:
    """Receive time for ``ts_init``: wall clock that never goes backwards."""
    return wall_ns()


def loads(raw: str | bytes) -> Any:
    """``json.loads`` with exact ``Decimal`` floats; invalid JSON is an ``InvalidResponse``."""
    try:
        return json.loads(raw, parse_float=Decimal)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise InvalidResponse(f"invalid JSON payload: {exc}") from None


def dec(value: object, field: str) -> Decimal:
    """Exact finite ``Decimal`` from a JSON number or numeric string."""
    if isinstance(value, bool) or value is None:
        raise AdapterError(f"field {field!r} is not a number: {value!r}")
    try:
        number = Decimal(value) if isinstance(value, Decimal | int) else Decimal(str(value))
    except InvalidOperation:
        raise AdapterError(f"field {field!r} is not a number: {value!r}") from None
    if not number.is_finite():
        raise AdapterError(f"field {field!r} is not finite: {value!r}")
    return number


def rfc3339_ns(text: object, field: str = "time") -> int:
    """Nanoseconds since the epoch for an RFC 3339 string with up to 9 fractional digits."""
    match = _RFC3339.match(text) if isinstance(text, str) else None
    if match is None:
        raise AdapterError(f"field {field!r} is not an RFC 3339 timestamp: {text!r}")
    year, month, day, hour, minute, second, frac, zone = match.groups()
    try:
        moment = datetime(
            int(year), int(month), int(day), int(hour), int(minute), int(second), tzinfo=UTC
        )
    except ValueError:
        raise AdapterError(f"field {field!r} is not a valid timestamp: {text!r}") from None
    seconds = (moment - _EPOCH) // timedelta(seconds=1)
    if zone not in ("Z", "z"):
        sign = 1 if zone[0] == "+" else -1
        seconds -= sign * (int(zone[1:3]) * 3600 + int(zone[4:6]) * 60)
    return seconds * 1_000_000_000 + int((frac or "").ljust(9, "0"))


def ns_to_datetime(ns: int) -> datetime:
    return _EPOCH + timedelta(microseconds=ns // 1000)


def to_utc(value: datetime, field: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ValueError(f"{field} must be a timezone-aware datetime")
    return value.astimezone(UTC)


def check_window(start: datetime, end: datetime) -> tuple[datetime, datetime]:
    start, end = to_utc(start, "start"), to_utc(end, "end")
    if start > end:
        raise ValueError("start must not be after end")
    return start, end


def interval_seconds(interval: str, supported: Sequence[str] = tuple(INTERVAL_SECONDS)) -> int:
    if interval not in INTERVAL_SECONDS or interval not in supported:
        raise ValueError(f"interval must be one of {sorted(supported)}, got {interval!r}")
    return INTERVAL_SECONDS[interval]


def rfc3339(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def strip_venue(symbol: str, venue: str) -> str:
    """Accept ``"VENUE:SYMBOL"`` or the bare symbol; reject empty input."""
    if not isinstance(symbol, str) or not symbol.strip():
        raise ValueError("symbol must be a nonempty string")
    prefix = f"{venue}:"
    bare = symbol[len(prefix) :] if symbol.upper().startswith(prefix) else symbol
    if not bare:
        raise ValueError(f"symbol {symbol!r} has no ticker after the venue")
    return bare


def bars_table(
    symbol: str,
    rows: Sequence[tuple[datetime, Decimal, Decimal, Decimal, Decimal, Decimal]],
    start: datetime,
    end: datetime,
) -> Table:
    """Table of bars with close time in ``[start, end]``, oldest first, duplicates dropped."""
    unique = {row[0]: row for row in rows if start <= row[0] <= end}
    ordered = [unique[ts] for ts in sorted(unique)]
    return Table(
        {
            "symbol": [symbol] * len(ordered),
            "ts": [row[0] for row in ordered],
            "open": [row[1] for row in ordered],
            "high": [row[2] for row in ordered],
            "low": [row[3] for row in ordered],
            "close": [row[4] for row in ordered],
            "volume": [row[5] for row in ordered],
        }
    )


def http_failure(exc: AdapterError) -> tuple[int | None, str]:
    """Status and body of an ``_http.request`` failure (``None`` for transport errors)."""
    match = _HTTP_STATUS.search(str(exc))
    if match is None:
        return None, str(exc)
    return int(match.group(1)), match.group(2) or ""


def ambiguous_submit(exc: AdapterError, status: int | None) -> bool:
    """A lost reply or duplicate client id cannot prove that no order exists."""
    return (
        isinstance(exc, TransportError | InvalidResponse)
        or status in (408, 409)
        or (status is not None and status >= 500)
    )


def json_message(detail: str) -> str:
    """The ``errorMessage`` / ``message`` / ``msg`` (SSI: ``{"code", "msg"}``) of a JSON error
    body, else the raw text."""
    try:
        body = json.loads(detail)
    except json.JSONDecodeError:
        return detail
    if isinstance(body, dict):
        for key in ("errorMessage", "message", "msg", "rejectReason"):
            if isinstance(body.get(key), str):
                return body[key]
    return detail


def plain(value: Decimal) -> str:
    """Decimal as a non-exponent string for order payloads."""
    return format(value, "f")


class EventPump:
    """Queue between a background source (WebSocket / HTTP stream) and ``Broker.events``.

    Synthetic events (for example HTTP order rejections, which no stream reports) enter via
    :meth:`put`; the source's failure is re-raised to the consumer instead of being lost.
    """

    def __init__(self) -> None:
        self._queue: asyncio.Queue[object] = asyncio.Queue()
        self._task: asyncio.Task[None] | None = None
        self._stop = object()

    def put(self, event: Event) -> None:
        self._queue.put_nowait(event)

    def start(self, source: Callable[[], AsyncIterator[Event]]) -> None:
        if self._task is not None:
            return

        async def run() -> None:
            try:
                async for event in source():
                    self._queue.put_nowait(event)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._queue.put_nowait(exc)
            else:
                self._queue.put_nowait(self._stop)

        self._task = asyncio.get_running_loop().create_task(run())

    async def iterate(self) -> AsyncIterator[Event]:
        while True:
            item = await self._queue.get()
            if item is self._stop:
                return
            if isinstance(item, BaseException):
                raise item
            yield item  # type: ignore[misc]

    async def close(self) -> None:
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self._queue.put_nowait(self._stop)
