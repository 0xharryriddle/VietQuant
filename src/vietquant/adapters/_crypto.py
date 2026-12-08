"""Shared helpers of the crypto adapters: windows, intervals, bar tables, local books, logs.

Nothing here talks to the network.  The exchange modules keep their own wire parsing; this
module holds only what is identical across them so each behaviour is implemented (and tested)
once.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator, Iterable, Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import TYPE_CHECKING, Any

from vietquant.core.domain import Side
from vietquant.runtime.clock import wall_ns
from vietquant.runtime.events import BookDelta, BookLevel, BookSnapshot, LogEvent

if TYPE_CHECKING:
    from vietquant.markets.base import MarketRules
    from vietquant.tables import Table

_UNIT_SECONDS = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800}
_INTERVAL = re.compile(r"^([1-9][0-9]*)([smhdw])$")
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def parse_interval(interval: str) -> int:
    """Seconds in an interval string such as ``"1m"``, ``"4h"``, ``"1d"``; ``ValueError`` else."""
    match = _INTERVAL.match(interval) if isinstance(interval, str) else None
    if match is None:
        raise ValueError(f"interval {interval!r} must look like '1m', '4h' or '1d' (s/m/h/d/w)")
    return int(match.group(1)) * _UNIT_SECONDS[match.group(2)]


def check_interval(interval: str, supported: Iterable[str], provider: str) -> int:
    """Seconds of ``interval`` if the provider supports it, else ``ValueError`` listing them."""
    seconds = parse_interval(interval)
    allowed = tuple(supported)
    if interval not in allowed:
        raise ValueError(f"{provider} does not support interval {interval!r}; use one of {allowed}")
    return seconds


def check_window(start: datetime, end: datetime) -> tuple[int, int]:
    """Validate a UTC-aware ``[start, end]`` window and return it in epoch milliseconds."""
    for name, value in (("start", start), ("end", end)):
        if not isinstance(value, datetime) or value.tzinfo is None:
            raise ValueError(f"{name} must be a timezone-aware datetime")
    if not start < end:
        raise ValueError("start must be before end")
    return to_ms(start), to_ms(end)


def to_ms(moment: datetime) -> int:
    return (moment - _EPOCH) // timedelta(milliseconds=1)


def from_seconds(seconds: int | float) -> datetime:
    return _EPOCH + timedelta(seconds=seconds)


def from_ms(ms: int) -> datetime:
    return _EPOCH + timedelta(milliseconds=ms)


def now_ns() -> int:
    """Receive time for ``ts_init``: wall clock that never goes backwards."""
    return wall_ns()


def iso_to_ns(text: str) -> int:
    """Nanoseconds since the epoch of an ISO-8601 timestamp (``...Z``, up to ns digits)."""
    match = re.match(r"^(.*?)(?:\.(\d+))?(Z|[+-]\d\d:\d\d)?$", text)
    if match is None:
        raise ValueError(f"unrecognised timestamp {text!r}")
    base, fraction, zone = match.groups()
    moment = datetime.fromisoformat(base + ("+00:00" if zone in (None, "Z") else zone))
    if moment.tzinfo is None:  # pragma: no cover - fromisoformat always sees an offset here
        moment = moment.replace(tzinfo=UTC)
    seconds = (moment - _EPOCH) // timedelta(seconds=1)
    nanos = int((fraction or "0").ljust(9, "0")[:9])
    return seconds * 1_000_000_000 + nanos


def decode_decimal(raw: str | bytes) -> Any:
    """JSON decode keeping every float exact as ``Decimal`` (money is never a binary float)."""
    return json.loads(raw, parse_float=Decimal)


def dec(value: Any, field: str) -> Decimal:
    """``Decimal`` of a wire value; names the field in the error."""
    try:
        out = Decimal(str(value))
    except Exception:
        raise ValueError(f"field {field!r}: not a decimal number: {value!r}") from None
    if not out.is_finite():
        raise ValueError(f"field {field!r}: not a finite number: {value!r}")
    return out


def plain(value: Decimal) -> str:
    """Positional notation (never ``1E+1``), as exchanges expect order prices and sizes."""
    return format(value, "f")


def bars_table(symbol: str, rows: Iterable[tuple[datetime, Any, Any, Any, Any, Any]]) -> Table:
    """Table of ``(close_ts, open, high, low, close, volume)`` rows, sorted, duplicates removed."""
    from vietquant.tables import Table

    unique: dict[datetime, tuple[datetime, Any, Any, Any, Any, Any]] = {}
    for row in rows:
        unique[row[0]] = row
    ordered = [unique[key] for key in sorted(unique)]
    names = ("ts", "open", "high", "low", "close", "volume")
    columns: dict[str, Sequence[object]] = {"symbol": [symbol] * len(ordered)}
    for index, name in enumerate(names):
        columns[name] = [row[index] for row in ordered]
    return Table(columns, name=f"bars:{symbol}")


def rules_from_info(info: dict[str, Any]) -> MarketRules:
    """``markets.crypto.spot_for`` rules from a ``symbol_info`` dict (tick and lot step)."""
    from vietquant.markets.crypto import spot_for

    return spot_for(info["tick_size"], info["lot_size"], symbol=str(info["symbol"]))


def log_event(source: str, level: str, message: str, **data: object) -> LogEvent:
    ts = now_ns()
    return LogEvent(
        ts_event=ts,
        ts_init=ts,
        level=level,
        message=message,
        source=source,
        data={key: str(value) for key, value in data.items()},
    )


class LocalBook:
    """Price -> size maps of both sides; the state an adapter keeps to detect bad books."""

    def __init__(self) -> None:
        self.bids: dict[Decimal, Decimal] = {}
        self.asks: dict[Decimal, Decimal] = {}

    def clear(self) -> None:
        self.bids.clear()
        self.asks.clear()

    def set_level(self, side: Side, price: Decimal, size: Decimal) -> None:
        book = self.bids if side is Side.BUY else self.asks
        if size == 0:
            book.pop(price, None)
        else:
            book[price] = size

    def best_bid(self) -> tuple[Decimal, Decimal] | None:
        if not self.bids:
            return None
        price = max(self.bids)
        return price, self.bids[price]

    def best_ask(self) -> tuple[Decimal, Decimal] | None:
        if not self.asks:
            return None
        price = min(self.asks)
        return price, self.asks[price]

    def crossed(self) -> bool:
        bid, ask = self.best_bid(), self.best_ask()
        return bid is not None and ask is not None and bid[0] >= ask[0]

    def trim(self, depth: int) -> list[tuple[Side, Decimal]]:
        """Drop levels beyond ``depth`` per side and return what was removed."""
        removed: list[tuple[Side, Decimal]] = []
        for side, book, reverse in ((Side.BUY, self.bids, True), (Side.SELL, self.asks, False)):
            for price in sorted(book, reverse=reverse)[depth:]:
                del book[price]
                removed.append((side, price))
        return removed

    def snapshot(self, instrument: str, ts_event: int, ts_init: int, sequence: int) -> BookSnapshot:
        return BookSnapshot(
            ts_event=ts_event,
            ts_init=ts_init,
            instrument=instrument,
            bids=tuple(
                BookLevel(price=p, size=self.bids[p]) for p in sorted(self.bids, reverse=True)
            ),
            asks=tuple(BookLevel(price=p, size=self.asks[p]) for p in sorted(self.asks)),
            sequence=sequence,
        )


def deltas(
    instrument: str,
    ts_event: int,
    ts_init: int,
    sequence: int,
    changes: Iterable[tuple[Side, Decimal, Decimal]],
) -> list[BookDelta]:
    return [
        BookDelta(
            ts_event=ts_event,
            ts_init=ts_init,
            instrument=instrument,
            side=side,
            price=price,
            size=size,
            sequence=sequence,
        )
        for side, price, size in changes
    ]


async def merge(*sources: AsyncIterator[Any]) -> AsyncIterator[Any]:
    """Interleave async iterators; the first error propagates and the rest are cancelled."""
    queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

    async def pump(source: AsyncIterator[Any]) -> None:
        try:
            async for item in source:
                await queue.put(("item", item))
            await queue.put(("done", None))
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            await queue.put(("error", exc))

    tasks = [asyncio.ensure_future(pump(source)) for source in sources]
    live = len(tasks)
    try:
        while live:
            kind, value = await queue.get()
            if kind == "item":
                yield value
            elif kind == "done":
                live -= 1
            else:
                raise value
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
