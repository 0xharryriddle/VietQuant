"""Bridge to any CCXT exchange: OHLCV history and polling-based trades, quotes, books and bars.

CCXT (the ``providers`` extra) is imported only inside methods.  Only public
endpoints are used, with CCXT's own rate limiter enabled.  Nothing here is real-time push:
``stream`` polls, so event latency is bounded by ``poll_interval`` and trades that occur
faster than one poll page can hold are lost (a ``LogEvent`` warns when a page comes back
full).  Use the native Binance, Coinbase or Kraken adapters for WebSocket feeds.

Prices and sizes arrive from CCXT as binary floats; they are converted through their shortest
repr, which is exact for any value the exchange printed with at most 15 significant digits.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Sequence
from datetime import datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Any

from vietquant.adapters._crypto import (
    bars_table,
    check_window,
    dec,
    from_ms,
    log_event,
    merge,
    now_ns,
    parse_interval,
    rules_from_info,
)
from vietquant.adapters.base import AdapterError, ProviderInfo
from vietquant.core.domain import Side
from vietquant.distribution import extra_install_command
from vietquant.runtime.events import (
    BarEvent,
    BookLevel,
    BookSnapshot,
    Event,
    QuoteTick,
    TradeTick,
    instrument_id,
)

if TYPE_CHECKING:
    from vietquant.markets.base import MarketRules
    from vietquant.tables import Table

CHANNELS = ("trades", "quotes", "book", "bars")
_SEEN_LIMIT = 5000


def _ccxt() -> Any:
    try:
        import ccxt
    except ImportError:
        raise AdapterError(
            f"the ccxt bridge needs the providers extra: {extra_install_command('providers')}"
        ) from None
    return ccxt


def _decimal(value: Any, field: str) -> Decimal:
    return dec(value, field)


class CcxtData:
    """Market data from any CCXT exchange id (``"binance"``, ``"kraken"``, ``"bybit"``...)."""

    info = ProviderInfo(
        name="ccxt",
        title="CCXT bridge (any supported exchange, public data)",
        markets=("crypto.spot",),
        data=True,
        streaming=True,
        trading=False,
        paper_trading=False,
        requires_key=False,
        free_tier=(
            "CCXT is MIT-licensed; public endpoints are keyless and limited by each exchange; "
            "streaming is polling"
        ),
        terms_url="https://github.com/ccxt/ccxt/blob/master/LICENSE.txt",
        docs_url="https://docs.ccxt.com/",
        extras=("providers",),
        verified=(
            "2026-11-20 with ccxt 4.5.93: fetch_ohlcv 1m and 1d, market metadata and polled "
            "trades, quotes and books on binance, kraken and coinbase (public endpoints)"
        ),
        notes=(
            "stream() polls: latency up to poll_interval, no push, trades beyond one page are lost",
            "history stops where the exchange's fetch_ohlcv stops returning candles",
        ),
    )

    def __init__(
        self,
        exchange: str = "binance",
        *,
        options: dict[str, Any] | None = None,
        poll_interval: float = 2.0,
        page_limit: int | None = None,
        trade_limit: int = 100,
        bar_interval: str = "1m",
        book_depth: int = 20,
    ) -> None:
        if not isinstance(exchange, str) or not exchange.isidentifier():
            raise ValueError(f"exchange {exchange!r} must be a CCXT exchange id such as 'binance'")
        if not poll_interval > 0:
            raise ValueError("poll_interval must be positive")
        if page_limit is not None and page_limit <= 0:
            raise ValueError("page_limit must be positive")
        if trade_limit <= 0 or book_depth <= 0:
            raise ValueError("trade_limit and book_depth must be positive")
        parse_interval(bar_interval)
        self.exchange_id = exchange
        self.poll_interval = poll_interval
        self.page_limit = page_limit
        self.trade_limit = trade_limit
        self.bar_interval = bar_interval
        self.book_depth = book_depth
        self._options = dict(options or {})
        self._client_obj: Any = None
        self._lock: asyncio.Lock | None = None

    @property
    def venue(self) -> str:
        return self.exchange_id.upper()

    def _client(self) -> Any:
        if self._client_obj is None:
            ccxt = _ccxt()
            cls = getattr(ccxt, self.exchange_id, None)
            if cls is None or self.exchange_id not in ccxt.exchanges:
                raise ValueError(f"exchange {self.exchange_id!r} is not a CCXT exchange id")
            self._client_obj = cls({"enableRateLimit": True, **self._options})
        return self._client_obj

    def _call(self, name: str, *args: Any, **kwargs: Any) -> Any:
        client = self._client()
        try:
            return getattr(client, name)(*args, **kwargs)
        except _ccxt().BaseError as exc:
            raise AdapterError(f"ccxt {self.exchange_id}.{name} failed: {exc}") from None

    async def _acall(self, name: str, *args: Any, **kwargs: Any) -> Any:
        if self._lock is None:
            self._lock = asyncio.Lock()
        async with self._lock:  # one request at a time: ccxt instances are not thread-safe
            return await asyncio.to_thread(self._call, name, *args, **kwargs)

    def _timeframe(self, interval: str) -> int:
        seconds = parse_interval(interval)
        frames = self._client().timeframes or {}
        if interval not in frames:
            raise ValueError(
                f"{self.exchange_id} does not support interval {interval!r}; "
                f"use one of {sorted(frames)}"
            )
        return seconds

    # ---------------------------------------------------------------------------------- REST
    def bars(self, symbol: str, interval: str, start: datetime, end: datetime) -> Table:
        """Closed bars with ``start <= bar close <= end`` from ``fetch_ohlcv`` (unified symbol)."""
        seconds = self._timeframe(interval)
        start_ms, end_ms = check_window(start, end)
        step = seconds * 1000
        horizon = min(end_ms, now_ns() // 1_000_000)
        cursor = max(0, start_ms - step)
        last_open = end_ms - step
        rows = []
        newest = -1
        while cursor <= last_open:
            page = self._call("fetch_ohlcv", symbol, interval, cursor, self.page_limit)
            if not page:
                break
            page_newest = int(page[-1][0])
            for row in page:
                try:
                    open_ms = int(row[0])
                    values = tuple(float(_decimal(row[i], f"ohlcv[{i}]")) for i in range(1, 6))
                except (IndexError, TypeError, ValueError) as exc:
                    raise AdapterError(
                        f"ccxt ohlcv {symbol}: malformed row {row!r}: {exc}"
                    ) from None
                if start_ms <= open_ms + step <= horizon and open_ms <= last_open:
                    rows.append((from_ms(open_ms + step), *values))
            if page_newest <= newest:
                break  # the exchange returned nothing newer: stop instead of looping
            newest = page_newest
            cursor = page_newest + step
        return bars_table(symbol, rows)

    def rules(self, symbol: str) -> MarketRules:
        """``markets.crypto.spot_for`` rules from the market's tick and lot steps."""
        return rules_from_info(self.symbol_info(symbol))

    def symbol_info(self, symbol: str) -> dict[str, Any]:
        """Tick, lot step and minimums of a unified symbol (needs tick-size precision mode)."""
        ccxt = _ccxt()
        client = self._client()
        try:
            client.load_markets()
            market = client.market(symbol)
        except ccxt.BaseError as exc:
            raise AdapterError(f"ccxt {self.exchange_id} market {symbol!r}: {exc}") from None
        mode = client.precisionMode

        def step(value: Any, name: str) -> Decimal:
            if value is None:
                raise AdapterError(f"{self.exchange_id} {symbol}: no {name} precision published")
            if mode == ccxt.TICK_SIZE:
                return _decimal(value, name)
            if mode == ccxt.DECIMAL_PLACES:
                return Decimal(1).scaleb(-int(value))
            raise AdapterError(
                f"{self.exchange_id}: significant-digits precision has no fixed step"
            )

        limits = market.get("limits", {})
        return {
            "symbol": market["symbol"],
            "base": market["base"],
            "quote": market["quote"],
            "status": "active" if market.get("active", True) else "inactive",
            "tick_size": step(market["precision"].get("price"), "price"),
            "lot_size": step(market["precision"].get("amount"), "amount"),
            "min_qty": _decimal((limits.get("amount") or {}).get("min") or 0, "min_qty"),
            "min_notional": _decimal((limits.get("cost") or {}).get("min") or 0, "min_notional"),
        }

    # ------------------------------------------------------------------------------ streaming
    def stream(self, symbols: Sequence[str], channels: Sequence[str]) -> AsyncIterator[Event]:
        """Polled events.  ``channels``: ``trades``, ``quotes``, ``book`` and/or ``bars``."""
        if not symbols:
            raise ValueError("symbols must not be empty")
        unknown = [c for c in channels if c not in CHANNELS]
        if unknown or not channels:
            raise AdapterError(f"ccxt streams support {CHANNELS}; got {list(channels)}")
        self._client()  # fail early (missing extra, unknown exchange)
        if "bars" in channels:
            self._timeframe(self.bar_interval)
        pollers: dict[str, Callable[[str, int], AsyncIterator[Event]]] = {
            "trades": self._poll_trades,
            "quotes": self._poll_quotes,
            "book": self._poll_book,
            "bars": self._poll_bars,
        }
        start_ms = now_ns() // 1_000_000
        sources = [
            pollers[channel](symbol, start_ms)
            for channel in dict.fromkeys(channels)
            for symbol in symbols
        ]
        return merge(*sources)

    async def _poll_trades(self, symbol: str, start_ms: int) -> AsyncIterator[Event]:
        seen: dict[str, None] = {}
        since = start_ms
        while True:
            rows = await self._acall("fetch_trades", symbol, since, self.trade_limit)
            fresh = []
            for row in rows:
                trade_id = str(
                    row.get("id") or f"{row['timestamp']}:{row['price']}:{row['amount']}"
                )
                if trade_id in seen or int(row["timestamp"]) < start_ms:
                    continue
                seen[trade_id] = None
                fresh.append(row)
            while len(seen) > _SEEN_LIMIT:
                del seen[next(iter(seen))]
            if len(rows) >= self.trade_limit and len(fresh) == len(rows):
                yield log_event(
                    "ccxt",
                    "warning",
                    "trade page came back full of new trades; some trades may have been missed",
                    exchange=self.exchange_id,
                    symbol=symbol,
                )
            for row in fresh:
                since = max(since, int(row["timestamp"]))
                yield trade_tick(self.venue, symbol, row, now_ns())
            await asyncio.sleep(self.poll_interval)

    async def _poll_quotes(self, symbol: str, start_ms: int) -> AsyncIterator[Event]:
        previous: tuple[Any, ...] | None = None
        while True:
            ticker = await self._acall("fetch_ticker", symbol)
            key = (
                ticker.get("bid"),
                ticker.get("bidVolume"),
                ticker.get("ask"),
                ticker.get("askVolume"),
            )
            if key != previous:
                previous = key
                if ticker.get("bid") is not None or ticker.get("ask") is not None:
                    ts = now_ns()
                    stamp = ticker.get("timestamp")
                    yield QuoteTick(
                        ts_event=int(stamp) * 1_000_000 if stamp else ts,
                        ts_init=ts,
                        instrument=instrument_id(self.venue, symbol),
                        bid=_decimal(ticker["bid"], "bid")
                        if ticker.get("bid") is not None
                        else None,
                        bid_size=_decimal(ticker.get("bidVolume") or 0, "bidVolume"),
                        ask=_decimal(ticker["ask"], "ask")
                        if ticker.get("ask") is not None
                        else None,
                        ask_size=_decimal(ticker.get("askVolume") or 0, "askVolume"),
                    )
            await asyncio.sleep(self.poll_interval)

    async def _poll_book(self, symbol: str, start_ms: int) -> AsyncIterator[Event]:
        counter = 0
        while True:
            book = await self._acall("fetch_order_book", symbol, self.book_depth)
            counter += 1
            ts = now_ns()
            stamp = book.get("timestamp")
            yield BookSnapshot(
                ts_event=int(stamp) * 1_000_000 if stamp else ts,
                ts_init=ts,
                instrument=instrument_id(self.venue, symbol),
                bids=tuple(
                    BookLevel(price=_decimal(p, "bid"), size=_decimal(s, "bid size"))
                    for p, s, *_ in book["bids"]
                ),
                asks=tuple(
                    BookLevel(price=_decimal(p, "ask"), size=_decimal(s, "ask size"))
                    for p, s, *_ in book["asks"]
                ),
                sequence=int(book["nonce"]) if book.get("nonce") is not None else counter,
            )
            await asyncio.sleep(self.poll_interval)

    async def _poll_bars(self, symbol: str, start_ms: int) -> AsyncIterator[Event]:
        step = parse_interval(self.bar_interval) * 1000
        last_emitted = (start_ms // step) * step - step  # bars opening before now are history
        while True:
            now_ms = now_ns() // 1_000_000
            rows = await self._acall("fetch_ohlcv", symbol, self.bar_interval, None, 3)
            for row in sorted(rows, key=lambda r: r[0]):
                open_ms = int(row[0])
                if open_ms > last_emitted and open_ms + step <= now_ms:
                    last_emitted = open_ms
                    yield BarEvent(
                        ts_event=(open_ms + step) * 1_000_000,
                        ts_init=now_ns(),
                        instrument=instrument_id(self.venue, symbol),
                        interval=self.bar_interval,
                        open=_decimal(row[1], "open"),
                        high=_decimal(row[2], "high"),
                        low=_decimal(row[3], "low"),
                        close=_decimal(row[4], "close"),
                        volume=_decimal(row[5], "volume"),
                    )
            await asyncio.sleep(self.poll_interval)

    async def close(self) -> None:
        client, self._client_obj = self._client_obj, None
        if client is not None and hasattr(client, "close"):
            await asyncio.to_thread(client.close)


def trade_tick(venue: str, symbol: str, row: dict[str, Any], ts_init: int) -> TradeTick:
    """``TradeTick`` from a CCXT unified trade dict (``side`` is the taker side when given)."""
    try:
        side = {"buy": Side.BUY, "sell": Side.SELL}.get(row.get("side") or "")
        return TradeTick(
            ts_event=int(row["timestamp"]) * 1_000_000,
            ts_init=ts_init,
            instrument=instrument_id(venue, symbol),
            price=_decimal(row["price"], "price"),
            size=_decimal(row["amount"], "amount"),
            aggressor=side,
            trade_id=str(row.get("id") or ""),
        )
    except (KeyError, TypeError) as exc:
        raise AdapterError(f"ccxt trade malformed ({exc!r})") from None


__all__ = ["CcxtData", "trade_tick"]
