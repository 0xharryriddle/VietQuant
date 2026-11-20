"""Coinbase Exchange public market data (``api.exchange.coinbase.com``, no API key).

History: ``GET /products/{id}/candles`` (granularity 1m/5m/15m/1h/6h/1d, at most 300 candles per
request, inclusive ``start``/``end``) paginated here in 300-candle windows.  Coinbase omits
buckets that had no trades; they are not filled.

Live data from ``wss://ws-feed.exchange.coinbase.com``: ``matches`` -> ``TradeTick``;
``level2_50`` (public, full aggregated book, updates batched every 50 ms) ->
``BookSnapshot``/``BookDelta`` and ``QuoteTick`` (emitted
whenever the best bid or offer changes).  The ``ticker``, ``full`` and ``level2`` channels are not
used: ``level2``/``full`` need authentication and ``ticker`` only fires on trades.  Closed bars
are produced by polling the candle endpoint a few seconds after each interval ends.

Limits: ``l2update`` carries no sequence number, so a gap cannot be detected directly.  The
adapter instead resyncs (reconnects for a fresh snapshot, with a ``LogEvent``) whenever the
local book becomes crossed and after every reconnect.  The ``sequence`` on book events is a
local per-product counter, not an exchange value.
"""

from __future__ import annotations

import asyncio
import re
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
    merge,
    now_ns,
    rules_from_info,
)
from vietquant.adapters.base import AdapterError, ProviderInfo
from vietquant.core.domain import Side
from vietquant.runtime.events import BarEvent, Event, QuoteTick, TradeTick, instrument_id

if TYPE_CHECKING:
    from vietquant.markets.base import MarketRules
    from vietquant.tables import Table

VENUE = "COINBASE"
GRANULARITY = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600, "6h": 21600, "1d": 86400}
CHANNELS = ("trades", "quotes", "book", "bars")
_MAX_CANDLES = 300
_PRODUCT = re.compile(r"^[A-Z0-9]{2,10}-[A-Z0-9]{2,10}$")


def _product(value: str) -> str:
    cleaned = value.replace("/", "-").upper() if isinstance(value, str) else ""
    if not _PRODUCT.match(cleaned):
        raise ValueError(f"symbol {value!r} is not a Coinbase product id such as 'BTC-USD'")
    return cleaned


def _iso(seconds: int) -> str:
    return from_seconds(seconds).strftime("%Y-%m-%dT%H:%M:%SZ")


class CoinbaseBookFeed:
    """Decoder of Coinbase ``match``, ``snapshot`` and ``l2update`` messages (pure).

    ``feed`` returns ``(events, resync)``; ``resync`` is true when the book became crossed and
    the caller should reconnect for a fresh snapshot.
    """

    def __init__(self, channels: Sequence[str]) -> None:
        self.channels = frozenset(channels)
        self.books: dict[str, LocalBook] = {}
        self.sequence: dict[str, int] = {}
        self._top: dict[str, tuple[Any, Any]] = {}

    def reset(self) -> None:
        self.books.clear()
        self.sequence.clear()
        self._top.clear()

    def feed(self, message: dict[str, Any], ts_init: int) -> tuple[list[Event], bool]:
        kind = message.get("type")
        try:
            if kind == "match":
                if "trades" not in self.channels:
                    return [], False
                return [self._trade(message, ts_init)], False
            if kind == "snapshot":
                return self._snapshot(message, ts_init), False
            if kind == "l2update":
                return self._update(message, ts_init)
        except (KeyError, TypeError) as exc:
            raise AdapterError(f"coinbase: malformed {kind} message ({exc!r})") from None
        if kind == "error":
            raise AdapterError(
                f"coinbase websocket error: {message.get('message')} ({message.get('reason')})"
            )
        return [], False  # subscriptions, heartbeat, last_match, ticker

    @staticmethod
    def _trade(message: dict[str, Any], ts_init: int) -> TradeTick:
        return TradeTick(
            ts_event=iso_to_ns(message["time"]),
            ts_init=ts_init,
            instrument=instrument_id(VENUE, message["product_id"]),
            price=dec(message["price"], "price"),
            size=dec(message["size"], "size"),
            # 'side' is the resting (maker) order's side: a maker sell means the taker bought
            aggressor=Side.BUY if message["side"] == "sell" else Side.SELL,
            trade_id=str(message["trade_id"]),
        )

    def _quote(self, product: str, ts_event: int, ts_init: int) -> list[Event]:
        book = self.books[product]
        bid, ask = book.best_bid(), book.best_ask()
        if (bid, ask) == self._top.get(product):
            return []
        self._top[product] = (bid, ask)
        if "quotes" not in self.channels:
            return []
        return [
            QuoteTick(
                ts_event=ts_event,
                ts_init=ts_init,
                instrument=instrument_id(VENUE, product),
                bid=bid[0] if bid else None,
                bid_size=bid[1] if bid else Decimal(0),
                ask=ask[0] if ask else None,
                ask_size=ask[1] if ask else Decimal(0),
            )
        ]

    def _snapshot(self, message: dict[str, Any], ts_init: int) -> list[Event]:
        product = message["product_id"]
        book = self.books.setdefault(product, LocalBook())
        book.clear()
        for side, key in ((Side.BUY, "bids"), (Side.SELL, "asks")):
            for price, size in message[key]:
                book.set_level(side, dec(price, key), dec(size, key))
        self.sequence[product] = self.sequence.get(product, 0) + 1
        out: list[Event] = []
        if "book" in self.channels:
            out.append(
                book.snapshot(
                    instrument_id(VENUE, product), ts_init, ts_init, self.sequence[product]
                )
            )
        self._top.pop(product, None)
        out.extend(self._quote(product, ts_init, ts_init))
        return out

    def _update(self, message: dict[str, Any], ts_init: int) -> tuple[list[Event], bool]:
        product = message["product_id"]
        book = self.books.get(product)
        if book is None:
            return [], False  # update before any snapshot: wait for the snapshot
        ts_event = iso_to_ns(message["time"]) if "time" in message else ts_init
        changes = []
        for side_name, price, size in message["changes"]:
            side = Side.BUY if side_name == "buy" else Side.SELL
            p, s = dec(price, "price"), dec(size, "size")
            book.set_level(side, p, s)
            changes.append((side, p, s))
        self.sequence[product] += 1
        if book.crossed():
            return [], True
        out: list[Event] = []
        if "book" in self.channels:
            out.extend(
                deltas(
                    instrument_id(VENUE, product),
                    ts_event,
                    ts_init,
                    self.sequence[product],
                    changes,
                )
            )
        out.extend(self._quote(product, ts_event, ts_init))
        return out, False


class CoinbaseData:
    """Coinbase Exchange public data.  ``bars`` is blocking; ``stream`` is an async generator."""

    info = ProviderInfo(
        name="coinbase",
        title="Coinbase Exchange (public market data)",
        markets=("crypto.spot",),
        data=True,
        streaming=True,
        trading=False,
        paper_trading=False,
        requires_key=False,
        free_tier=(
            "Keyless public REST (10 requests/second/IP, bursts to 15) and WebSocket market "
            "data (matches, level2_50); 300 candles per request"
        ),
        terms_url="https://www.coinbase.com/legal/market_data",
        docs_url="https://docs.cdp.coinbase.com/exchange/introduction/welcome",
        extras=("live",),
        verified=(
            "2026-11-20: public candles BTC-USD 1m (11 h) and 1d (400 d, 2 windows), product "
            "metadata, and the WebSocket feed for 80 s (match, level2_50 snapshot + l2update); "
            "the REST bars poller emitted one closed 1m bar"
        ),
        notes=(
            "level2 and full channels need authentication and are not used",
            "l2update has no sequence number: gaps are caught by crossed-book detection only",
            "buckets without trades are absent from candles and are not filled",
        ),
    )

    def __init__(
        self,
        *,
        base_url: str = "https://api.exchange.coinbase.com",
        ws_url: str = "wss://ws-feed.exchange.coinbase.com",
        bar_interval: str = "1m",
        bar_delay_seconds: float = 3.0,
        requests_per_second: float = 5.0,
    ) -> None:
        check_interval(bar_interval, GRANULARITY, "coinbase")
        if bar_delay_seconds < 0:
            raise ValueError("bar_delay_seconds must be non-negative")
        self._base = base_url.rstrip("/")
        self._ws_url = ws_url
        self.bar_interval = bar_interval
        self.bar_delay_seconds = bar_delay_seconds
        self._limiter = _http.RateLimiter(requests_per_second)

    # ---------------------------------------------------------------------------------- REST
    def _candles(
        self, product: str, granularity: int, first_open: int, last_open: int
    ) -> list[Any]:
        page = _http.get_json(
            f"{self._base}/products/{product}/candles",
            params={"granularity": granularity, "start": _iso(first_open), "end": _iso(last_open)},
            limiter=self._limiter,
        )
        if not isinstance(page, list):
            raise AdapterError(f"candles {product}: expected a list, got {type(page).__name__}")
        return page

    def bars(self, symbol: str, interval: str, start: datetime, end: datetime) -> Table:
        """Closed bars with ``start <= bar close <= end``, oldest first (300-candle windows)."""
        product = _product(symbol)
        seconds = check_interval(interval, GRANULARITY, "coinbase")
        start_ms, end_ms = check_window(start, end)
        horizon = min(end_ms // 1000, now_ns() // 1_000_000_000)
        # open of the first bar that can close >= start, on the bucket grid so windows tile exactly
        cursor = (start_ms // 1000 - seconds) // seconds * seconds
        last_open = end_ms // 1000 - seconds
        rows = []
        while cursor <= last_open:
            window_end = min(cursor + (_MAX_CANDLES - 1) * seconds, last_open)
            for row in self._candles(product, seconds, cursor, window_end):
                try:
                    open_s = int(row[0])
                    values = (
                        float(dec(row[3], "open")),
                        float(dec(row[2], "high")),
                        float(dec(row[1], "low")),
                        float(dec(row[4], "close")),
                        float(dec(row[5], "volume")),
                    )
                except (IndexError, TypeError, ValueError) as exc:
                    raise AdapterError(f"candles {product}: malformed row {row!r}: {exc}") from None
                close_s = open_s + seconds
                if start_ms // 1000 <= close_s <= horizon:
                    rows.append((from_seconds(close_s), *values))
            cursor = window_end + seconds
        return bars_table(product, rows)

    async def close(self) -> None:  # stateless: streams close their own connections
        return None

    def rules(self, symbol: str) -> MarketRules:
        """``markets.crypto.spot_for`` rules from the product's increments."""
        return rules_from_info(self.symbol_info(symbol))

    def symbol_info(self, symbol: str) -> dict[str, Any]:
        """Tick (``quote_increment``), lot step (``base_increment``) and minimums."""
        product = _product(symbol)
        entry = _http.get_json(f"{self._base}/products/{product}", limiter=self._limiter)
        try:
            return {
                "symbol": entry["id"],
                "base": entry["base_currency"],
                "quote": entry["quote_currency"],
                "status": entry["status"],
                "tick_size": dec(entry["quote_increment"], "quote_increment"),
                "lot_size": dec(entry["base_increment"], "base_increment"),
                "min_qty": dec(
                    entry.get("base_min_size", entry["base_increment"]), "base_min_size"
                ),
                "min_notional": dec(entry.get("min_market_funds", "0"), "min_market_funds"),
                "trading_disabled": bool(entry.get("trading_disabled", False)),
            }
        except (KeyError, TypeError) as exc:
            raise AdapterError(f"product {product}: unexpected payload ({exc!r})") from None

    # ------------------------------------------------------------------------------ streaming
    def stream(self, symbols: Sequence[str], channels: Sequence[str]) -> AsyncIterator[Event]:
        """Live events.  ``channels``: ``trades``, ``quotes``, ``book`` and/or ``bars``."""
        if not symbols:
            raise ValueError("symbols must not be empty")
        unknown = [c for c in channels if c not in CHANNELS]
        if unknown or not channels:
            raise AdapterError(f"coinbase streams support {CHANNELS}; got {list(channels)}")
        products = [_product(s) for s in symbols]
        wanted = list(dict.fromkeys(channels))
        sources = []
        if any(c in wanted for c in ("trades", "quotes", "book")):
            sources.append(self._stream_ws(products, wanted))
        if "bars" in wanted:
            sources.append(self._poll_bars(products))
        return merge(*sources)

    async def _stream_ws(self, products: list[str], channels: list[str]) -> AsyncIterator[Event]:
        from vietquant.adapters._ws import RECONNECTED, stream_messages

        names = []
        if "trades" in channels:
            names.append("matches")
        if "quotes" in channels or "book" in channels:
            names.append("level2_50")
        subscribe = {"type": "subscribe", "product_ids": products, "channels": names}
        feed = CoinbaseBookFeed(channels)
        sockets: list[Any] = []

        def remember(ws: Any) -> None:
            sockets[:] = [ws]

        async for message in stream_messages(
            self._ws_url, [subscribe], decode=decode_decimal, on_connect=remember
        ):
            if message is RECONNECTED:
                feed.reset()
                yield log_event(
                    "coinbase", "warning", "websocket reconnected; waiting for snapshot"
                )
                continue
            if not isinstance(message, dict):
                continue
            events, resync = feed.feed(message, now_ns())
            for event in events:
                yield event
            if resync:
                yield log_event(
                    "coinbase",
                    "warning",
                    "order book crossed (update stream inconsistent); reconnecting for a snapshot",
                    product=message.get("product_id", ""),
                )
                feed.reset()
                await sockets[0].close()

    async def _poll_bars(self, products: list[str]) -> AsyncIterator[Event]:
        seconds = GRANULARITY[self.bar_interval]
        emitted: dict[str, int] = {}
        while True:
            now = now_ns() / 1e9
            boundary = (int(now) // seconds + 1) * seconds
            await asyncio.sleep(max(0.0, boundary + self.bar_delay_seconds - now))
            open_s = boundary - seconds
            for product in products:
                for attempt in range(3):
                    page = await asyncio.to_thread(self._candles, product, seconds, open_s, open_s)
                    hit = [row for row in page if int(row[0]) == open_s]
                    if hit or attempt == 2:
                        break
                    await asyncio.sleep(2.0)
                if not hit or emitted.get(product) == open_s:
                    continue  # a bucket without trades produces no candle
                emitted[product] = open_s
                yield bar_event(product, self.bar_interval, hit[0], seconds, now_ns())


def bar_event(
    product: str, interval: str, row: Sequence[Any], seconds: int, ts_init: int
) -> BarEvent:
    """``BarEvent`` from one candle row ``[time, low, high, open, close, volume]``."""
    close_s = int(row[0]) + seconds
    return BarEvent(
        ts_event=close_s * 1_000_000_000,
        ts_init=ts_init,
        instrument=instrument_id(VENUE, product),
        interval=interval,
        open=dec(row[3], "open"),
        high=dec(row[2], "high"),
        low=dec(row[1], "low"),
        close=dec(row[4], "close"),
        volume=dec(row[5], "volume"),
    )


__all__ = ["CoinbaseBookFeed", "CoinbaseData", "bar_event"]
