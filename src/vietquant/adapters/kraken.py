"""Kraken spot public market data (``api.kraken.com`` REST, ``ws.kraken.com/v2`` WebSocket).

History: ``GET /0/public/OHLC`` returns at most the **latest 720 candles** whatever ``since`` is
(about 12 hours of 1m bars, 720 days of 1d bars).  ``bars`` raises ``AdapterError`` when the
requested window starts before the available history unless ``allow_partial=True``; it never
pretends the data is complete.

Live data from WebSocket v2: ``trade``, ``ticker`` (best bid/offer on every change), ``book``
and ``ohlc``.  Kraken's book updates carry no sequence number but a CRC32 ``checksum`` of the
top 10 levels; every update is verified against the local book (price and quantity formatted
with the pair's decimals from ``AssetPairs``) and a mismatch, like every reconnect, emits a
``LogEvent`` and resubscribes for a fresh snapshot.  ``BookDelta.sequence`` is a local counter.
Levels pushed out of the subscribed depth are removed with explicit zero-size deltas.

Closed bars: the ``ohlc`` channel streams the forming candle; a candle is emitted as a
``BarEvent`` when the next interval's candle first appears, with the last values Kraken sent for
it.  Trades printed after Kraken's final update for that candle are not reflected.
"""

from __future__ import annotations

import re
import zlib
from collections.abc import AsyncIterator, Sequence
from datetime import datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Any

from vietquant.adapters import _http
from vietquant.adapters._crypto import (
    LocalBook,
    bars_table,
    check_interval,
    check_window,
    dec,
    decode_decimal,
    deltas,
    from_seconds,
    iso_to_ns,
    log_event,
    now_ns,
    rules_from_info,
)
from vietquant.adapters.base import AdapterError, ProviderInfo
from vietquant.core.domain import Side
from vietquant.runtime.events import BarEvent, Event, QuoteTick, TradeTick, instrument_id

if TYPE_CHECKING:
    from vietquant.markets.base import MarketRules
    from vietquant.tables import Table

VENUE = "KRAKEN"
INTERVAL_MINUTES = {
    "1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "4h": 240, "1d": 1440, "1w": 10080,
    "15d": 21600,
}  # fmt: skip
_LABEL = {minutes: label for label, minutes in INTERVAL_MINUTES.items()}
CHANNELS = ("trades", "quotes", "book", "bars")
BOOK_DEPTHS = (10, 25, 100, 500, 1000)
_OHLC_LIMIT = 720
_PAIR = re.compile(r"^[A-Z0-9]{2,10}/[A-Z0-9]{2,10}$")
_ALIASES = {"XBT": "BTC", "XDG": "DOGE"}


def _symbol(value: str) -> str:
    """``"XBT/USD"`` or ``"btc/usd"`` -> ``"BTC/USD"`` (v2 naming); ValueError otherwise."""
    cleaned = value.upper() if isinstance(value, str) else ""
    if not _PAIR.match(cleaned):
        raise ValueError(f"symbol {value!r} must look like 'BTC/USD' (BASE/QUOTE)")
    base, quote = cleaned.split("/")
    return f"{_ALIASES.get(base, base)}/{_ALIASES.get(quote, quote)}"


def _digits(value: Decimal, places: int) -> str:
    text = format(value.quantize(Decimal(1).scaleb(-places)), "f").replace(".", "")
    return text.lstrip("0")


def book_checksum(book: LocalBook, price_decimals: int, qty_decimals: int) -> int:
    """Kraken v2 book checksum: CRC32 over the top 10 asks (ascending) then bids (descending).

    Each level is ``price`` then ``qty`` with the decimal point and leading zeros removed.
    """
    parts = []
    for price in sorted(book.asks)[:10]:
        parts.append(_digits(price, price_decimals) + _digits(book.asks[price], qty_decimals))
    for price in sorted(book.bids, reverse=True)[:10]:
        parts.append(_digits(price, price_decimals) + _digits(book.bids[price], qty_decimals))
    return zlib.crc32("".join(parts).encode())


class KrakenFeed:
    """Decoder of Kraken WebSocket v2 messages (pure).

    ``precisions`` maps ``"BTC/USD"`` to ``(price_decimals, qty_decimals)`` and is required for
    symbols on the ``book`` channel.  ``feed`` returns ``(events, resync)``.
    """

    def __init__(
        self,
        channels: Sequence[str],
        *,
        depth: int = 10,
        precisions: dict[str, tuple[int, int]] | None = None,
    ) -> None:
        self.channels = frozenset(channels)
        self.depth = depth
        self.precisions = precisions or {}
        self.books: dict[str, LocalBook] = {}
        self.sequence: dict[str, int] = {}
        self._bars: dict[tuple[str, int], dict[str, Any]] = {}

    def reset(self) -> None:
        self.books.clear()
        self.sequence.clear()

    def feed(self, message: dict[str, Any], ts_init: int) -> tuple[list[Event], bool]:
        channel = message.get("channel")
        try:
            if "error" in message and message.get("success") is False:
                raise AdapterError(f"kraken subscription refused: {message['error']}")
            if channel == "trade":
                return [self._trade(t, ts_init) for t in message["data"]], False
            if channel == "ticker":
                return [self._quote(t, ts_init) for t in message["data"]], False
            if channel == "book":
                return self._book(message, ts_init)
            if channel == "ohlc":
                return self._ohlc(message, ts_init), False
            if channel == "status":
                return self._status(message), False
        except (KeyError, TypeError, ValueError) as exc:
            raise AdapterError(f"kraken: malformed {channel} message ({exc!r})") from None
        return [], False  # heartbeat, subscription acknowledgements

    @staticmethod
    def _status(message: dict[str, Any]) -> list[Event]:
        return [
            log_event("kraken", "warning", f"engine status {item['system']}", system=item["system"])
            for item in message.get("data", [])
            if item.get("system") not in ("online", None)
        ]

    @staticmethod
    def _trade(item: dict[str, Any], ts_init: int) -> TradeTick:
        return TradeTick(
            ts_event=iso_to_ns(item["timestamp"]),
            ts_init=ts_init,
            instrument=instrument_id(VENUE, item["symbol"]),
            price=dec(item["price"], "price"),
            size=dec(item["qty"], "qty"),
            aggressor=Side.BUY if item["side"] == "buy" else Side.SELL,  # taker side
            trade_id=str(item["trade_id"]),
        )

    @staticmethod
    def _quote(item: dict[str, Any], ts_init: int) -> QuoteTick:
        return QuoteTick(
            ts_event=iso_to_ns(item["timestamp"]) if "timestamp" in item else ts_init,
            ts_init=ts_init,
            instrument=instrument_id(VENUE, item["symbol"]),
            bid=dec(item["bid"], "bid"),
            bid_size=dec(item["bid_qty"], "bid_qty"),
            ask=dec(item["ask"], "ask"),
            ask_size=dec(item["ask_qty"], "ask_qty"),
        )

    def _book(self, message: dict[str, Any], ts_init: int) -> tuple[list[Event], bool]:
        out: list[Event] = []
        resync = False
        for item in message["data"]:
            symbol = item["symbol"]
            instrument = instrument_id(VENUE, symbol)
            book = self.books.setdefault(symbol, LocalBook())
            is_snapshot = message["type"] == "snapshot"
            if is_snapshot:
                book.clear()
            elif symbol not in self.sequence:
                continue  # update before a snapshot
            changes = []
            for side, key in ((Side.BUY, "bids"), (Side.SELL, "asks")):
                for level in item[key]:
                    price, qty = dec(level["price"], "price"), dec(level["qty"], "qty")
                    book.set_level(side, price, qty)
                    changes.append((side, price, qty))
            for side, price in book.trim(self.depth):
                changes.append((side, price, Decimal(0)))
            self.sequence[symbol] = self.sequence.get(symbol, 0) + 1
            if "checksum" in item and not self._valid(symbol, book, int(item["checksum"])):
                resync = True
                continue
            ts_event = iso_to_ns(item["timestamp"]) if "timestamp" in item else ts_init
            if is_snapshot:
                out.append(book.snapshot(instrument, ts_event, ts_init, self.sequence[symbol]))
            else:
                out.extend(deltas(instrument, ts_event, ts_init, self.sequence[symbol], changes))
        if resync:
            for symbol in {item["symbol"] for item in message["data"]}:
                self.books.pop(symbol, None)
                self.sequence.pop(symbol, None)
        return (out if "book" in self.channels else []), resync

    def _valid(self, symbol: str, book: LocalBook, expected: int) -> bool:
        if symbol not in self.precisions:
            raise AdapterError(f"kraken: no price/quantity decimals known for {symbol}")
        return book_checksum(book, *self.precisions[symbol]) == expected

    def _ohlc(self, message: dict[str, Any], ts_init: int) -> list[Event]:
        if "bars" not in self.channels:
            return []
        out: list[Event] = []
        is_snapshot = message["type"] == "snapshot"
        grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
        for candle in message["data"]:
            grouped.setdefault((candle["symbol"], int(candle["interval"])), []).append(candle)
        for key, candles in grouped.items():
            minutes = key[1]
            prior = self._bars.get(key)
            if is_snapshot:
                # everything but the newest candle is closed; on the first snapshot that is
                # history the caller never asked for, after a reconnect it fills the gap
                if prior is not None:
                    for candle in candles[:-1]:
                        if iso_to_ns(candle["interval_begin"]) >= prior["begin"]:
                            out.append(self._bar(candle, minutes, ts_init))
                newest = candles[-1]
                begin = iso_to_ns(newest["interval_begin"])
                if prior is None or begin >= prior["begin"]:
                    self._bars[key] = {"begin": begin, "candle": newest}
                continue
            for candle in candles:
                begin = iso_to_ns(candle["interval_begin"])
                held = self._bars.get(key)
                if held is not None and begin > held["begin"]:
                    out.append(self._bar(held["candle"], minutes, ts_init))
                if held is None or begin >= held["begin"]:
                    self._bars[key] = {"begin": begin, "candle": candle}
        return out

    @staticmethod
    def _bar(candle: dict[str, Any], minutes: int, ts_init: int) -> BarEvent:
        label = _LABEL.get(minutes)
        if label is None:
            raise ValueError(f"unsupported ohlc interval {minutes}")
        return BarEvent(
            ts_event=iso_to_ns(candle["interval_begin"]) + minutes * 60 * 1_000_000_000,
            ts_init=ts_init,
            instrument=instrument_id(VENUE, candle["symbol"]),
            interval=label,
            open=dec(candle["open"], "open"),
            high=dec(candle["high"], "high"),
            low=dec(candle["low"], "low"),
            close=dec(candle["close"], "close"),
            volume=dec(candle["volume"], "volume"),
        )


class KrakenData:
    """Kraken spot public data.  ``bars`` is blocking; ``stream`` is an async generator."""

    info = ProviderInfo(
        name="kraken",
        title="Kraken spot (public market data)",
        markets=("crypto.spot",),
        data=True,
        streaming=True,
        trading=False,
        paper_trading=False,
        requires_key=False,
        free_tier=(
            "Keyless public REST (about 1 request/second/IP is safe) and WebSocket v2; OHLC "
            "returns only the latest 720 candles"
        ),
        terms_url="https://www.kraken.com/legal",
        docs_url="https://docs.kraken.com/api/",
        extras=("live",),
        verified=(
            "2026-11-20: public OHLC XBT/USD 1m and 1d, AssetPairs, and WebSocket v2 for 80 s "
            "(trade, ticker, book depth 10 with no checksum mismatch over about 25,000 book "
            "deltas, ohlc with one closed 1m bar)"
        ),
        notes=(
            "OHLC history is capped at 720 candles per request; shorter history raises unless "
            "allow_partial=True",
            "book has no sequence numbers; integrity is the CRC32 checksum",
        ),
    )

    def __init__(
        self,
        *,
        base_url: str = "https://api.kraken.com",
        ws_url: str = "wss://ws.kraken.com/v2",
        bar_interval: str = "1m",
        book_depth: int = 10,
        requests_per_second: float = 1.0,
    ) -> None:
        check_interval(bar_interval, INTERVAL_MINUTES, "kraken")
        if book_depth not in BOOK_DEPTHS:
            raise ValueError(f"book_depth must be one of {BOOK_DEPTHS}")
        self._base = base_url.rstrip("/")
        self._ws_url = ws_url
        self.bar_interval = bar_interval
        self.book_depth = book_depth
        self._limiter = _http.RateLimiter(requests_per_second)

    # ---------------------------------------------------------------------------------- REST
    def _get(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        payload = _http.get_json(f"{self._base}{path}", params=params, limiter=self._limiter)
        if not isinstance(payload, dict) or not isinstance(payload.get("result"), dict):
            raise AdapterError(f"kraken {path}: unexpected payload")
        if payload.get("error"):
            raise AdapterError(f"kraken {path} error: {payload['error']}")
        return payload["result"]

    def bars(
        self,
        symbol: str,
        interval: str,
        start: datetime,
        end: datetime,
        *,
        allow_partial: bool = False,
    ) -> Table:
        """Closed bars with ``start <= bar close <= end``; only the latest 720 candles exist."""
        pair = _symbol(symbol)
        minutes = INTERVAL_MINUTES.get(interval)
        seconds = check_interval(interval, INTERVAL_MINUTES, "kraken")
        start_ms, end_ms = check_window(start, end)
        start_s, end_s = start_ms // 1000, end_ms // 1000
        horizon = min(end_s, now_ns() // 1_000_000_000)
        first_expected = (
            -(-start_s // seconds) * seconds - seconds
        )  # open of first bar closing >= start
        last_open = end_s - seconds
        since = first_expected - 1
        rows: list[Any] = []
        earliest: int | None = None
        while True:
            result = self._get(
                "/0/public/OHLC", {"pair": pair, "interval": minutes, "since": since}
            )
            last = result.pop("last", None)
            page = next(iter(result.values()), None)
            if not isinstance(page, list):
                raise AdapterError(f"kraken OHLC {pair}: unexpected payload")
            if not page:
                break
            if earliest is None:
                earliest = int(page[0][0])
            for row in page:
                try:
                    open_s = int(row[0])
                    values = (
                        float(dec(row[1], "open")),
                        float(dec(row[2], "high")),
                        float(dec(row[3], "low")),
                        float(dec(row[4], "close")),
                        float(dec(row[6], "volume")),
                    )
                except (IndexError, TypeError, ValueError) as exc:
                    raise AdapterError(
                        f"kraken OHLC {pair}: malformed row {row!r}: {exc}"
                    ) from None
                close_s = open_s + seconds
                if start_s <= close_s <= horizon:  # the newest candle is still forming
                    rows.append((from_seconds(close_s), *values))
            newest = int(page[-1][0])
            if len(page) < _OHLC_LIMIT or newest >= last_open or last is None or int(last) <= since:
                break
            since = int(last)
        if earliest is not None and earliest > first_expected and not allow_partial:
            raise AdapterError(
                f"kraken keeps only the latest {_OHLC_LIMIT} {interval} candles; the earliest "
                f"available opens {from_seconds(earliest):%Y-%m-%d %H:%M}Z, after the requested "
                f"start (pass allow_partial=True to accept the shorter history)"
            )
        return bars_table(pair, rows)

    def rules(self, symbol: str) -> MarketRules:
        """``markets.crypto.spot_for`` rules from the pair's tick size and lot decimals."""
        return rules_from_info(self.symbol_info(symbol))

    def symbol_info(self, symbol: str) -> dict[str, Any]:
        """Tick, lot step, decimals and minimums from ``AssetPairs`` (exact ``Decimal``)."""
        pair = _symbol(symbol)
        entry: Any = next(iter(self._get("/0/public/AssetPairs", {"pair": pair}).values()), None)
        try:
            lot_decimals = int(entry["lot_decimals"])
            return {
                "symbol": pair,
                "altname": entry["altname"],
                "base": entry["base"],
                "quote": entry["quote"],
                "status": entry["status"],
                "tick_size": dec(entry["tick_size"], "tick_size"),
                "lot_size": Decimal(1).scaleb(-lot_decimals),
                "min_qty": dec(entry["ordermin"], "ordermin"),
                "min_notional": dec(entry.get("costmin", "0"), "costmin"),
                "price_decimals": int(entry["pair_decimals"]),
                "qty_decimals": lot_decimals,
            }
        except (KeyError, TypeError) as exc:
            raise AdapterError(f"AssetPairs {pair}: unexpected payload ({exc!r})") from None

    # ------------------------------------------------------------------------------ streaming
    def stream(self, symbols: Sequence[str], channels: Sequence[str]) -> AsyncIterator[Event]:
        """Live events.  ``channels``: ``trades``, ``quotes``, ``book`` and/or ``bars``."""
        if not symbols:
            raise ValueError("symbols must not be empty")
        unknown = [c for c in channels if c not in CHANNELS]
        if unknown or not channels:
            raise AdapterError(f"kraken streams support {CHANNELS}; got {list(channels)}")
        pairs = [_symbol(s) for s in symbols]
        return self._stream(pairs, list(dict.fromkeys(channels)))

    def _subscriptions(self, pairs: list[str], channels: Sequence[str]) -> list[dict[str, Any]]:
        params: dict[str, dict[str, Any]] = {
            "trades": {"channel": "trade"},
            "quotes": {"channel": "ticker"},
            "book": {"channel": "book", "depth": self.book_depth},
            "bars": {"channel": "ohlc", "interval": INTERVAL_MINUTES[self.bar_interval]},
        }
        return [{"method": "subscribe", "params": {**params[c], "symbol": pairs}} for c in channels]

    async def _stream(self, pairs: list[str], channels: list[str]) -> AsyncIterator[Event]:
        import asyncio

        from vietquant.adapters._ws import RECONNECTED, stream_messages

        precisions: dict[str, tuple[int, int]] = {}
        if "book" in channels:
            for pair in pairs:
                info = await asyncio.to_thread(self.symbol_info, pair)
                precisions[pair] = (info["price_decimals"], info["qty_decimals"])
        feed = KrakenFeed(channels, depth=self.book_depth, precisions=precisions)
        sockets: list[Any] = []

        def remember(ws: Any) -> None:
            sockets[:] = [ws]

        async for message in stream_messages(
            self._ws_url,
            self._subscriptions(pairs, channels),
            decode=decode_decimal,
            on_connect=remember,
        ):
            if message is RECONNECTED:
                feed.reset()
                yield log_event("kraken", "warning", "websocket reconnected; waiting for snapshots")
                continue
            if not isinstance(message, dict):
                continue
            events, resync = feed.feed(message, now_ns())
            for event in events:
                yield event
            if resync:
                yield log_event(
                    "kraken",
                    "warning",
                    "book checksum mismatch; reconnecting for a fresh snapshot",
                )
                await sockets[0].close()

    async def close(self) -> None:  # stateless
        return None


__all__ = ["BarEvent", "KrakenData", "KrakenFeed", "book_checksum"]
