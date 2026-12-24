"""Hyperliquid perpetuals: public market data and a testnet-first broker (I/O shell).

``HyperliquidData`` streams ``l2Book``/``l2``, ``trades``, ``bbo`` and ``activeAssetCtx`` as
``BookSnapshot``/``BookDelta``, ``TradeTick``, ``QuoteTick`` and ``FundingEvent``, and reads the
``info`` endpoint for ``bars`` (``candleSnapshot``), ``funding_history`` and ``rules``.
``HyperliquidBroker`` signs and posts ``order``, ``cancel``, ``cancelByCloid`` and
``scheduleCancel`` actions, follows ``orderUpdates`` and ``userFills`` over a websocket, and reads
``clearinghouseState`` and ``frontendOpenOrders`` for positions, account and reconciliation.

This module opens sockets and posts requests; every format lives in the sans-IO core
:mod:`vietquant.adapters.hyperliquid_wire` and the signing primitives in
:mod:`vietquant.adapters.eth_sign`.  Both are standard library only; ``stream`` and the broker's
user stream need the ``live`` extra (``websockets``).  See ``docs/hyperliquid.md``.

Networks: the broker defaults to ``testnet``.  ``network="mainnet"`` raises unless the
environment sets ``VIETQUANT_ALLOW_MAINNET=1`` and the broker gets a positive
``max_order_notional``; the cap is checked before an order is signed.  The broker's hosts must
agree with its network (:func:`check_hosts`).  Credentials come from
``credential()``: ``HYPERLIQUID_TESTNET_PRIVATE_KEY`` (an API wallet key is enough and safer) and
optionally ``HYPERLIQUID_TESTNET_ACCOUNT_ADDRESS`` (the account the wallet trades for; the
signer's own address when absent); the mainnet pair is ``HYPERLIQUID_MAINNET_*``.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from collections import deque
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import replace
from datetime import datetime
from decimal import ROUND_HALF_EVEN, Context, Decimal
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from vietquant import diagnostics as diag
from vietquant.adapters import _http, eth_sign
from vietquant.adapters import hyperliquid_wire as wire
from vietquant.adapters._crypto import (
    bars_table,
    check_window,
    decode_decimal,
    from_ms,
    log_event,
    now_ns,
)
from vietquant.adapters.base import (
    AdapterError,
    OrderRequest,
    ProviderInfo,
    RestoredOrder,
    UnknownOutcome,
    credential,
    is_post_only,
    is_reduce_only,
)
from vietquant.core.domain import Side
from vietquant.runtime.events import (
    AccountEvent,
    BookSnapshot,
    Event,
    FillEvent,
    FundingEvent,
    OrderEvent,
    OrderState,
    PositionEvent,
    TradeTick,
    split_instrument,
)

if TYPE_CHECKING:
    from vietquant.markets.base import MarketRules
    from vietquant.tables import Table

VENUE = wire.VENUE
_MODULE = __name__
_INTERVAL_SECONDS = {
    "1m": 60,
    "3m": 180,
    "5m": 300,
    "15m": 900,
    "30m": 1800,
    "1h": 3600,
    "2h": 7200,
    "4h": 14400,
    "8h": 28800,
    "12h": 43200,
    "1d": 86400,
    "3d": 259200,
    "1w": 604800,
}  # fmt: skip  (the monthly "1M" candle has no fixed length)
_INFO_WEIGHT_LIGHT = 2  # l2Book, allMids, clearinghouseState, orderStatus (rate-limits page)
_INFO_WEIGHT_DEFAULT = 20
_HEARTBEAT_SECONDS = 25.0  # the server closes a connection quiet for 60 s
_FILL_PARK_NS = 3_000_000_000  # how long a fill waits for the response that names its order
_PARK_CHECK_SECONDS = 1.0
_MAX_RESYNCS = 5  # book resyncs allowed within a minute before the stream gives up
_MID_TTL_S = 1.0  # how long an ``allMids`` answer serves the notional checks and market prices
_MIN_DEAD_MAN_S = 10.0  # scheduleCancel needs 5 s of lead; leave room for a late heartbeat

#: The host of each network (its REST and WebSocket URLs share it).
HOSTS = {network: urlsplit(url).hostname or "" for network, url in wire.API_URL.items()}

_INFO = diag.probe(_MODULE, "info_request")
_SUBMIT = diag.probe(_MODULE, "submit")  # order request -> exchange acknowledgement
_CANCEL = diag.probe(_MODULE, "cancel")
_RECONCILE = diag.probe(_MODULE, "reconcile")


# ---------------------------------------------------------------------------------- transport
class _WeightLimiter:
    """Sliding one-minute budget of request weights (``rate-limits-and-user-limits``: 1200 per
    minute per IP; this keeps below ``per_minute``).  Thread-safe."""

    def __init__(self, per_minute: int) -> None:
        if per_minute < 1:
            raise ValueError("weight budget must be positive")
        self._budget = per_minute
        self._spent: deque[tuple[float, int]] = deque()
        self._lock = threading.Lock()

    def _prune(self, now: float) -> int:
        while self._spent and now - self._spent[0][0] >= 60.0:
            self._spent.popleft()
        return sum(weight for _, weight in self._spent)

    def acquire(self, weight: int) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                used = self._prune(now)
                if used + weight <= self._budget or not self._spent:
                    self._spent.append((now, weight))
                    return
                wait = self._spent[0][0] + 60.0 - now
            diag.count(_MODULE, "rate_limit_waits")
            time.sleep(max(wait, 0.01))

    def charge(self, weight: int) -> None:
        """Record weight that is only known after the response (items returned)."""
        if weight > 0:
            with self._lock:
                self._spent.append((time.monotonic(), weight))


class _Api:
    """Blocking ``/info`` and ``/exchange`` client of one network (run it in a thread)."""

    def __init__(self, base_url: str, per_minute: int) -> None:
        self.base = base_url.rstrip("/")
        self._limiter = _WeightLimiter(per_minute)

    def info(self, body: dict[str, Any], *, weight: int = _INFO_WEIGHT_DEFAULT) -> Any:
        self._limiter.acquire(weight)
        with _INFO:
            return _http.post_json(f"{self.base}/info", body)

    def charge(self, weight: int) -> None:
        self._limiter.charge(weight)

    def exchange(self, payload: dict[str, Any], *, weight: int = 1) -> Any:
        self._limiter.acquire(weight)
        return _http.post_json(f"{self.base}/exchange", payload)


def _first_open(start_ms: int, seconds: int) -> int:
    """Open time (epoch ms) of the first bar that closes at or after ``start_ms``."""
    width = seconds * 1000
    return -(-start_ms // width) * width - width


def check_hosts(network: str, *urls: str) -> None:
    """Fail closed: the broker's URLs must agree with ``network``; ``ValueError`` otherwise.

    ``testnet`` talks only to the testnet host; ``mainnet`` (behind its own gate) to any host
    but the testnet one, where its real-money signatures do not belong.  Schemes must be
    ``https`` or ``wss``.
    """
    testnet = HOSTS["testnet"]
    for url in urls:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
        if parts.scheme not in ("https", "wss"):
            raise ValueError(f"{url!r}: use an https:// or wss:// URL")
        if network != "mainnet" and host != testnet:
            kind = "the mainnet host" if host == HOSTS["mainnet"] else "not the testnet host"
            raise ValueError(
                f"host {host!r} is {kind}: network='testnet' only talks to {testnet!r}; use "
                "network='mainnet' (VIETQUANT_ALLOW_MAINNET=1 and max_order_notional) for "
                "real-money hosts"
            )
        if network == "mainnet" and host == testnet:
            raise ValueError(
                f"host {host!r} is the testnet host: network='mainnet' signs real-money "
                "actions; use network='testnet' for it"
            )


def _explain(exc: AdapterError) -> AdapterError:
    text = str(exc)
    if "HTTP 429" in text:
        return AdapterError(
            "hyperliquid rate limit (HTTP 429): back off; limits are per IP and per address "
            f"(rate-limits-and-user-limits). {text}"
        )
    return exc


def _wrap(exc: wire.WireError) -> AdapterError:
    return AdapterError(f"hyperliquid: {exc}")


# ------------------------------------------------------------------------------------- data
class HyperliquidData:
    """Hyperliquid perpetuals market data.  REST methods block; ``stream`` is an async generator.

    ``network`` is ``"mainnet"`` (default for data) or ``"testnet"``.  ``book_source`` picks the
    book channel: ``"l2Book"`` (documented snapshots, pushed every few seconds in a quiet market:
    observed 2026-12-08) or ``"l2"`` (block-rate snapshot plus diffs, emitted as ``BookDelta``).
    """

    info = ProviderInfo(
        name="hyperliquid",
        title="Hyperliquid perpetuals (public market data)",
        markets=("crypto.perp",),
        data=True,
        streaming=True,
        trading=False,
        paper_trading=False,
        requires_key=False,
        free_tier=(
            "Keyless public info API and websocket; per IP 1200 request weight a minute, 10 "
            "websocket connections, 1000 subscriptions; candleSnapshot keeps the latest 5000 "
            "candles per interval"
        ),
        terms_url="https://app.hyperliquid.xyz/terms",
        docs_url="https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api",
        extras=("live",),
        verified=(
            "2026-12-08 public mainnet, keyless: info meta, metaAndAssetCtxs, l2Book, "
            "candleSnapshot, fundingHistory; a 60 s websocket run for BTC and ETH decoded 1,180 "
            "events (12 BookSnapshot, 916 QuoteTick, 186 TradeTick, 66 FundingEvent) and a "
            "parallel 60 s l2 run 4,959 book events, without a decode error; l2 diffs rebuilt "
            "the l2Book pushes exactly"
        ),
        notes=(
            "first-dex perpetuals only; builder-deployed 'dex:COIN' perps and spot are refused",
            "l2Book is pushed every few seconds when quiet; use book_source='l2' for block rate",
            "activeAssetCtx has no exchange timestamp: FundingEvent.ts_event equals ts_init",
            "bars: candleSnapshot returns at most the latest 5000 candles of an interval",
        ),
    )

    def __init__(
        self,
        *,
        network: str = "mainnet",
        book_source: str = "l2Book",
        weight_per_minute: int = 1000,
        base_url: str | None = None,
        ws_url: str | None = None,
    ) -> None:
        if network not in wire.API_URL:
            raise ValueError(f"network must be one of {tuple(wire.API_URL)}")
        if book_source not in wire.BOOK_SOURCES:
            raise ValueError(f"book_source must be one of {wire.BOOK_SOURCES}")
        self.network = network
        self.book_source = book_source
        self._api = _Api(base_url or wire.API_URL[network], weight_per_minute)
        self._ws_url = ws_url or wire.WS_URL[network]
        self._assets: dict[str, wire.AssetInfo] | None = None

    # ---------------------------------------------------------------------------- REST
    def _post(self, body: dict[str, Any], *, weight: int = _INFO_WEIGHT_DEFAULT) -> Any:
        try:
            return self._api.info(body, weight=weight)
        except AdapterError as exc:
            raise _explain(exc) from None

    def assets(self, *, refresh: bool = False) -> dict[str, wire.AssetInfo]:
        """Perpetual universe of the first dex (``meta``), cached for the object's life."""
        if self._assets is None or refresh:
            try:
                self._assets = wire.parse_meta(self._post({"type": "meta"}))
            except wire.WireError as exc:
                raise _wrap(exc) from None
        return self._assets

    def _asset(self, symbol: str) -> wire.AssetInfo:
        coin = wire.coin_of(symbol)
        try:
            return self.assets()[coin]
        except KeyError:
            raise AdapterError(
                f"hyperliquid has no perpetual {coin!r} (see meta.universe)"
            ) from None

    def symbol_info(self, symbol: str) -> dict[str, Any]:
        """Asset index, size decimals, base tick and lot from ``meta`` (exact ``Decimal``)."""
        item = self._asset(symbol)
        return {
            "symbol": item.coin,
            "asset": item.asset,
            "sz_decimals": item.sz_decimals,
            "max_leverage": item.max_leverage,
            "delisted": item.delisted,
            "lot_size": Decimal(1).scaleb(-item.sz_decimals),
            "tick_size": wire.price_steps(item.sz_decimals)[0][1],
        }

    def rules(self, symbol: str) -> MarketRules:
        """``crypto.perp`` rules whose tick ladder is the documented price rule.

        A price is valid when it has at most 5 significant figures and at most ``6 - szDecimals``
        decimals (integers always): the ladder holds the tick of each decade.  The lot is
        ``10 ** -szDecimals``; the taker fee is the base tier 0.045% (maker 0.015%); margin is the
        initial margin at the asset's maximum leverage (margin tiers are not modelled).
        """
        from dataclasses import replace

        from vietquant.markets.base import TickLadder
        from vietquant.markets.crypto import perpetual_for

        item = self._asset(symbol)
        steps = wire.price_steps(item.sz_decimals)
        base = perpetual_for(
            steps[0][1],
            Decimal(1).scaleb(-item.sz_decimals),
            symbol=item.coin,
            margin=Decimal(1) / Decimal(max(item.max_leverage, 1)),
            taker_bps=Decimal("4.5"),
            maker_bps=Decimal("1.5"),
        )
        return replace(
            base,
            ticks=TickLadder(steps),
            notes=(
                "24/7 UTC; prices: at most 5 significant figures and 6 - szDecimals decimals, "
                "integers always valid (hyperliquid docs: tick-and-lot-size)",
                "taker 4.5 bps and maker 1.5 bps at fee tier 0 "
                "(https://hyperliquid.gitbook.io/hyperliquid-docs/trading/fees); funding hourly",
                f"initial margin 1/{item.max_leverage} (maximum leverage); tiers not modelled",
            ),
        )

    def book(self, symbol: str) -> BookSnapshot:
        """Current top-of-book snapshot (``l2Book`` info request, at most 20 levels a side)."""
        coin = self._asset(symbol).coin
        data = self._post({"type": "l2Book", "coin": coin}, weight=_INFO_WEIGHT_LIGHT)
        try:
            return wire.decode_book(data, now_ns())
        except wire.WireError as exc:
            raise _wrap(exc) from None

    def funding(self, symbols: Sequence[str] | None = None) -> list[FundingEvent]:
        """Current funding rate, mark, oracle and open interest (``metaAndAssetCtxs``)."""
        payload = self._post({"type": "metaAndAssetCtxs"})
        ts = now_ns()
        try:
            universe, contexts = payload[0]["universe"], payload[1]
            wanted = None if symbols is None else {wire.coin_of(s) for s in symbols}
            return [
                wire.decode_asset_ctx(item["name"], ctx, ts)
                for item, ctx in zip(universe, contexts, strict=True)
                if (wanted is None or item["name"] in wanted) and not item.get("isDelisted")
            ]
        except (KeyError, TypeError, IndexError, ValueError) as exc:
            raise AdapterError(
                f"hyperliquid metaAndAssetCtxs: unexpected payload ({exc!r})"
            ) from None

    def bars(
        self,
        symbol: str,
        interval: str,
        start: datetime,
        end: datetime,
        *,
        allow_partial: bool = False,
    ) -> Table:
        """Closed candles with ``start <= close <= end`` (``ts`` is the close, UTC).

        ``candleSnapshot`` returns the latest 5000 candles of the window: a longer window raises
        ``AdapterError`` unless ``allow_partial=True``, and so does an empty answer (older
        candles of a fine interval are gone).  The forming candle is never returned.
        """
        coin = self._asset(symbol).coin
        if interval not in wire.CANDLE_INTERVALS:
            raise ValueError(
                f"hyperliquid has no interval {interval!r}; use one of {wire.CANDLE_INTERVALS}"
            )
        start_ms, end_ms = check_window(start, end)
        seconds = _INTERVAL_SECONDS.get(interval)
        query_start = start_ms - (seconds or 31 * 86400) * 1000
        rows = self._post(
            {
                "type": "candleSnapshot",
                "req": {
                    "coin": coin,
                    "interval": interval,
                    "startTime": query_start,
                    "endTime": end_ms,
                },
            }
        )
        self._api.charge(len(rows) // 60)
        try:
            candles = wire.decode_candles(rows)
        except wire.WireError as exc:
            raise _wrap(exc) from None
        now_ms = now_ns() // 1_000_000
        if not allow_partial:
            if not candles:
                raise AdapterError(
                    f"hyperliquid returned no {interval} candles for {coin} in the window; it "
                    f"keeps only the latest {wire.MAX_CANDLES} per interval (allow_partial=True "
                    "accepts an empty result)"
                )
            if (
                seconds
                and len(candles) >= wire.MAX_CANDLES
                and candles[0].open_ms >= _first_open(start_ms, seconds) + seconds * 1000
            ):
                raise AdapterError(
                    f"hyperliquid keeps only the latest {wire.MAX_CANDLES} {interval} candles; the "
                    f"earliest returned opens {from_ms(candles[0].open_ms):%Y-%m-%d %H:%M}Z, "
                    "after the "
                    "requested start (pass allow_partial=True to accept the shorter history)"
                )
        return bars_table(
            coin,
            (
                (
                    from_ms(c.close_ms),
                    float(c.open),
                    float(c.high),
                    float(c.low),
                    float(c.close),
                    float(c.volume),
                )
                for c in candles
                if start_ms <= c.close_ms <= min(end_ms, now_ms)
            ),
        )

    def funding_history(self, symbol: str, start: datetime, end: datetime) -> list[FundingEvent]:
        """Hourly funding rates paid in ``[start, end]`` as settled events (oldest first)."""
        coin = self._asset(symbol).coin
        start_ms, end_ms = check_window(start, end)
        out: list[FundingEvent] = []
        cursor = start_ms
        for _ in range(500):  # 500 rows a page: 500 pages is 28 years of hourly rates
            rows = self._post(
                {"type": "fundingHistory", "coin": coin, "startTime": cursor, "endTime": end_ms}
            )
            self._api.charge(len(rows) // 20)
            try:
                page = wire.decode_funding_history(coin, rows, now_ns())
            except wire.WireError as exc:
                raise _wrap(exc) from None
            out.extend(page)
            if len(rows) < wire.MAX_FUNDING_ROWS:
                break
            cursor = int(rows[-1]["time"]) + 1
        return out

    # ------------------------------------------------------------------------- streaming
    def stream(self, symbols: Sequence[str], channels: Sequence[str]) -> AsyncIterator[Event]:
        """Live events.  ``channels`` among ``trades``, ``quotes``, ``book`` and ``funding``."""
        if not symbols:
            raise ValueError("symbols must not be empty")
        unknown = [c for c in channels if c not in wire.CHANNELS]
        if unknown or not channels:
            raise AdapterError(f"hyperliquid streams support {wire.CHANNELS}; got {list(channels)}")
        coins = list(dict.fromkeys(wire.coin_of(s) for s in symbols))
        return self._stream(coins, list(dict.fromkeys(channels)))

    async def _stream(self, coins: list[str], channels: list[str]) -> AsyncIterator[Event]:
        from vietquant.adapters._ws import RECONNECTED, stream_messages

        assets = await asyncio.to_thread(self.assets)
        missing = [c for c in coins if c not in assets]
        if missing:  # a subscription to an unknown coin makes the server drop the connection
            raise AdapterError(f"hyperliquid has no perpetual {missing} (see meta.universe)")
        feed = wire.HyperliquidFeed(channels, book_source=self.book_source)
        resyncs: deque[float] = deque(maxlen=_MAX_RESYNCS)
        sockets: list[Any] = []
        beat: list[asyncio.Task[None]] = []

        async def heartbeat(ws: Any) -> None:
            while True:
                await asyncio.sleep(_HEARTBEAT_SECONDS)
                await ws.send(json.dumps(wire.PING))

        def connected(ws: Any) -> None:
            sockets[:] = [ws]
            for task in beat:
                task.cancel()
            beat[:] = [asyncio.ensure_future(heartbeat(ws))]

        try:
            async for message in stream_messages(
                self._ws_url,
                wire.market_subscriptions(coins, channels, book_source=self.book_source),
                decode=decode_decimal,
                on_connect=connected,
            ):
                if message is RECONNECTED:
                    feed.reset()
                    diag.count(_MODULE, "reconnects")
                    yield log_event(
                        "hyperliquid",
                        "warning",
                        "websocket reconnected; books resynchronise from fresh snapshots",
                    )
                    continue
                if not isinstance(message, dict):
                    continue
                diag.count(_MODULE, "messages")
                try:
                    events, resync = feed.feed(message, now_ns())
                except wire.WireError as exc:
                    raise _wrap(exc) from None
                for event in events:
                    yield event
                if resync:
                    now = time.monotonic()
                    resyncs.append(now)
                    if len(resyncs) == resyncs.maxlen and now - resyncs[0] < 60.0:
                        # 30 new connections a minute are allowed: do not reconnect in a loop
                        raise AdapterError(
                            f"hyperliquid book failed its consistency checks {len(resyncs)} times "
                            "within a minute; stopping instead of reconnecting again"
                        )
                    await sockets[0].close()
        finally:
            for task in beat:
                task.cancel()

    async def close(self) -> None:  # stateless: streams end with their generators
        return None

    @staticmethod
    def selftest() -> list[str]:
        """Offline checks: signing vectors, decoders and the price rule; returns the problems."""
        problems = [f"wire: {p}" for p in wire.selftest()]

        def check(name: str, ok: bool) -> None:
            if not ok:
                problems.append(name)

        steps = wire.price_steps(5)
        check(
            "BTC price ladder (szDecimals 5)",
            steps == ((Decimal(0), Decimal("0.1")), (Decimal(10000), Decimal(1))),
        )
        feed = wire.HyperliquidFeed(wire.CHANNELS)
        ts = 1_700_000_000_500_000_000
        feed.reset()  # a reconnect: the next trades message is gap-fill, not history
        trade = {
            "channel": "trades",
            "data": [
                {"coin": "BTC", "side": "B", "px": "100.5", "sz": "0.25", "time": 1700000000000,
                 "hash": "0x0", "tid": 7, "users": ["0x0", "0x0"]},
            ],
        }  # fmt: skip
        feed.feed(
            {
                "channel": "subscriptionResponse",
                "data": {"subscription": {"type": "trades", "coin": "BTC"}},
            },
            ts,
        )
        events, _ = feed.feed(trade, ts)
        check(
            "trade decodes with the taker side",
            len(events) == 1
            and isinstance(events[0], TradeTick)
            and events[0].aggressor is Side.BUY,
        )
        again, _ = feed.feed(trade, ts)
        check("a replayed trade is dropped", not again)
        ctx = {"channel": "activeAssetCtx", "data": {"coin": "BTC", "ctx": {
            "funding": "0.0000125", "openInterest": "10", "markPx": "100", "oraclePx": "99",
        }}}  # fmt: skip
        funding, _ = feed.feed(ctx, ts)
        check(
            "activeAssetCtx decodes to an hourly FundingEvent",
            len(funding) == 1
            and isinstance(funding[0], FundingEvent)
            and funding[0].rate == Decimal("0.0000125")
            and funding[0].interval_ns == wire.FUNDING_INTERVAL_NS,
        )
        return problems


# ----------------------------------------------------------------------------------- broker
_CLOSED = object()
_ONE = Decimal(1)


class _Failure:
    """Queue item that makes ``events()`` raise: the user stream gave up."""

    __slots__ = ("error",)

    def __init__(self, error: AdapterError) -> None:
        self.error = error


def _already_gone(error: str) -> bool:
    """The documented cancel error for an order that no longer rests (error-responses page)."""
    text = error.lower()
    return "never placed" in text or "already canceled" in text or "filled" in text


def _round_price(price: Decimal, sz_decimals: int) -> Decimal:
    """Round to the nearest valid price: 5 significant figures, ``6 - szDecimals`` decimals."""
    if price >= 10**5:
        return price.quantize(_ONE, rounding=ROUND_HALF_EVEN)
    rounded = Context(prec=wire.MAX_SIG_FIGS, rounding=ROUND_HALF_EVEN).create_decimal(price)
    places = Decimal(1).scaleb(-max(wire.MAX_DECIMALS_PERP - sz_decimals, 0))
    return rounded.quantize(places, rounding=ROUND_HALF_EVEN)


class _Tracked:
    __slots__ = ("cloid", "coin", "oid", "state")

    def __init__(self, coin: str, cloid: str) -> None:
        self.coin = coin
        self.cloid = cloid
        self.oid: int | None = None
        self.state = OrderState.SUBMITTED


class HyperliquidBroker:
    """Hyperliquid perpetuals broker, testnet by default.  Not run against a live exchange here.

    ``connect`` reads the credentials, loads ``meta`` and subscribes to ``orderUpdates`` and
    ``userFills`` of the account (it fails if the subscriptions are not acknowledged).  ``submit``
    returns once the exchange answers the signed request; acceptance, fills and cancels arrive as
    events.  An order the exchange or the local checks refuse becomes an ``OrderEvent``
    ``REJECTED`` with the reason; authentication, signature, network and rate-limit errors raise
    ``AdapterError``.  A submit whose answer is lost or unreadable raises ``UnknownOutcome``; a
    market order whose mid price cannot be read raises a plain ``AdapterError`` (not sent).

    ``base_url`` / ``ws_url`` must agree with ``network`` (:func:`check_hosts`); a mainnet
    broker's ``info`` says ``paper_trading=False``.  ``restore_orders`` makes the fills of an
    earlier run's orders reach their client ids and lets ``cancel`` address those orders.

    ``order_type`` ``"limit"`` (time in force ``gtc``, ``ioc`` or ``post_only``) and ``"market"``
    (sent as an IOC limit ``slippage`` beyond the mid price, as the official SDK does).
    ``tags={"reduce_only": "1"}`` (read through ``base.is_reduce_only``) sets reduce-only, and
    ``tags={"post_only": "1"}`` (``base.is_post_only``) sends a ``gtc`` limit as ``post_only``.
    Prices and sizes must already satisfy the tick and lot rule: they are refused, never rounded.
    """

    info = ProviderInfo(
        name="hyperliquid-testnet",
        title="Hyperliquid perpetuals testnet broker",
        markets=("crypto.perp",),
        data=False,
        streaming=True,
        trading=True,
        paper_trading=True,
        requires_key=True,
        free_tier=(
            "Free testnet with mock USDC (faucet needs a mainnet deposit with the same address); "
            "address limit: 1 request per 1 USDC traded after a 10,000 request buffer"
        ),
        terms_url="https://app.hyperliquid.xyz/terms",
        docs_url="https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api",
        env=("HYPERLIQUID_TESTNET_PRIVATE_KEY", "HYPERLIQUID_TESTNET_ACCOUNT_ADDRESS"),
        extras=("live",),
        reduce_only=True,
        time_in_force=("gtc", "ioc"),
        post_only=True,
        verified=(
            "2026-12-08: L1 action signing equals the official Python SDK 0.24.1 byte for byte "
            "(frozen vectors); public info reads and the orderUpdates and userFills streams of a "
            "public account were decoded. No signed request was sent to testnet or mainnet "
            "(no testnet keys available)"
        ),
        notes=(
            "mainnet needs VIETQUANT_ALLOW_MAINNET=1 and a positive max_order_notional; "
            "mainnet keys: HYPERLIQUID_MAINNET_PRIVATE_KEY, HYPERLIQUID_MAINNET_ACCOUNT_ADDRESS",
            "use an API wallet key (it cannot withdraw) and the master account as the address",
            "pure Python signing takes a few milliseconds and is not constant time",
            "first-dex perpetuals only; no TP/SL, TWAP or modify",
        ),
    )

    def __init__(
        self,
        *,
        network: str = "testnet",
        max_order_notional: Decimal | int | str | None = None,
        vault_address: str | None = None,
        slippage: Decimal | str = Decimal("0.05"),
        expires_after_ms: int | None = None,
        weight_per_minute: int = 1000,
        base_url: str | None = None,
        ws_url: str | None = None,
        mid_ttl_s: float = _MID_TTL_S,
    ) -> None:
        if network not in wire.API_URL:
            raise ValueError(f"network must be one of {tuple(wire.API_URL)}")
        cap = None if max_order_notional is None else Decimal(str(max_order_notional))
        if cap is not None and not cap > 0:
            raise ValueError("max_order_notional must be positive")
        if mid_ttl_s < 0:
            raise ValueError("mid_ttl_s must not be negative")
        if network == "mainnet":
            if os.environ.get("VIETQUANT_ALLOW_MAINNET") != "1":
                raise AdapterError(
                    "mainnet trading is off: set VIETQUANT_ALLOW_MAINNET=1 in the environment "
                    "and pass a positive max_order_notional"
                )
            if cap is None:
                raise AdapterError("mainnet trading needs a positive max_order_notional")
        if vault_address is not None and not wire.is_address(vault_address):
            raise ValueError("vault_address must be 0x followed by 40 hex digits")
        if expires_after_ms is not None and expires_after_ms < 1:
            raise ValueError("expires_after_ms must be positive")
        self.network = network
        self.max_order_notional = cap
        self._vault = vault_address.lower() if vault_address else None
        self._slippage = Decimal(str(slippage))
        if not Decimal(0) < self._slippage < 1:
            raise ValueError("slippage must be in (0, 1)")
        self._ttl_ms = expires_after_ms
        self._mid_ttl_s = mid_ttl_s
        self._mids: tuple[float, Mapping[str, Any]] | None = None  # (monotonic time, allMids)
        self._api = _Api(base_url or wire.API_URL[network], weight_per_minute)
        self._ws_url = ws_url or wire.WS_URL[network]
        check_hosts(network, self._api.base, self._ws_url)
        self._mainnet = network == "mainnet"
        if self._mainnet:
            self.info = replace(type(self).info, paper_trading=False)
        self._key: bytes | None = None
        self._signer = ""
        self._account = ""
        self._assets: dict[str, wire.AssetInfo] = {}
        self._nonces = wire.NonceSource()
        self._index = wire.OrderIndex()
        self._ufeed = wire.HyperliquidUserFeed(self._index)
        self._tracked: dict[str, _Tracked] = {}
        self._queue: asyncio.Queue[Any] = asyncio.Queue()
        self._task: asyncio.Task[None] | None = None
        self._ready: asyncio.Future[None] | None = None
        self._acks: set[str] = set()

    def __repr__(self) -> str:  # never shows the key
        return f"HyperliquidBroker(network={self.network!r}, account={self._account or None!r})"

    # ----------------------------------------------------------------------- lifecycle
    def _env(self, suffix: str) -> str:
        return f"HYPERLIQUID_{self.network.upper()}_{suffix}"

    async def connect(self) -> None:
        if self._task is not None:
            return
        try:
            self._key = eth_sign.private_key_bytes(credential(self._env("PRIVATE_KEY")) or "")
        except eth_sign.SignatureError:  # never echo the value
            raise AdapterError(
                f"{self._env('PRIVATE_KEY')} must be a 32-byte private key in hex"
            ) from None
        self._signer = eth_sign.address_of(self._key).lower()
        configured = credential(self._env("ACCOUNT_ADDRESS"), required=False)
        self._account = (self._vault or configured or self._signer).lower()
        try:
            self._assets = wire.parse_meta(await self._post_info({"type": "meta"}))
        except wire.WireError as exc:
            raise _wrap(exc) from None
        loop = asyncio.get_running_loop()
        self._ready = loop.create_future()
        self._task = loop.create_task(self._run_user_stream())
        try:
            await asyncio.wait_for(asyncio.shield(self._ready), timeout=20)
        except TimeoutError:
            await self.close()
            raise AdapterError(
                "hyperliquid: user stream subscriptions were not acknowledged"
            ) from None
        except BaseException:
            await self.close()
            raise

    async def close(self) -> None:
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self._queue.put_nowait(_CLOSED)

    def _require_connected(self) -> None:
        if self._task is None or self._key is None:
            raise AdapterError("call connect() first")

    # ---------------------------------------------------------------------- user stream
    async def _run_user_stream(self) -> None:
        from vietquant.adapters._ws import RECONNECTED, stream_messages

        sockets: list[Any] = []
        beat: list[asyncio.Task[None]] = []

        async def heartbeat(ws: Any) -> None:
            quiet = 0.0
            while True:
                await asyncio.sleep(_PARK_CHECK_SECONDS)
                for event in self._ufeed.expire(now_ns(), _FILL_PARK_NS):
                    self._queue.put_nowait(event)
                quiet += _PARK_CHECK_SECONDS
                if quiet >= _HEARTBEAT_SECONDS:
                    quiet = 0.0
                    await ws.send(json.dumps(wire.PING))

        def connected(ws: Any) -> None:
            sockets[:] = [ws]
            for task in beat:
                task.cancel()
            beat[:] = [asyncio.ensure_future(heartbeat(ws))]

        try:
            async for message in stream_messages(
                self._ws_url,
                wire.user_subscriptions(self._account),
                decode=decode_decimal,
                on_connect=connected,
            ):
                if message is RECONNECTED:
                    self._ufeed.reset()
                    diag.count(_MODULE, "reconnects")
                    self._queue.put_nowait(
                        log_event(
                            "hyperliquid",
                            "warning",
                            "user stream reconnected; fills are replayed from the snapshot and "
                            "open orders are re-checked",
                            state="reconnected",
                        )
                    )
                    await self._resync_orders()
                    continue
                if isinstance(message, dict):
                    self._handle(message)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if self._ready is not None and not self._ready.done():
                self._ready.set_exception(exc)
            self._queue.put_nowait(log_event("hyperliquid", "error", f"user stream stopped: {exc}"))
            self._queue.put_nowait(
                _Failure(AdapterError(f"hyperliquid: user stream stopped: {exc}"))
            )
        finally:
            for task in beat:
                task.cancel()

    def _handle(self, message: dict[str, Any]) -> None:
        channel = message.get("channel")
        diag.count(_MODULE, "messages")
        if channel == "subscriptionResponse":
            self._acks.add(str(message["data"]["subscription"].get("type")))
            if {"orderUpdates", "userFills"} <= self._acks:
                if self._ready is not None and not self._ready.done():
                    self._ready.set_result(None)
            return
        try:
            events = self._ufeed.feed(message, now_ns())
        except wire.WireError as exc:
            diag.record_error(_MODULE, "decode", exc)
            self._queue.put_nowait(log_event("hyperliquid", "error", str(exc)))
            return
        for event in events:
            self._emit(event)

    def _emit(self, event: Event) -> None:
        if isinstance(event, OrderEvent):
            tracked = self._tracked.get(event.client_order_id)
            if tracked is not None:
                tracked.state = event.state
                if event.venue_order_id:
                    tracked.oid = int(event.venue_order_id)
                if event.state.is_terminal:
                    del self._tracked[event.client_order_id]
            if event.state.is_terminal:
                self._index.retire(event.client_order_id)
            if event.state is OrderState.REJECTED:
                diag.count(_MODULE, "rejects")
        self._queue.put_nowait(event)

    async def _resync_orders(self) -> None:
        """After a reconnect, ask the exchange for the status of each order still tracked."""
        with _RECONCILE:
            for client_id, tracked in list(self._tracked.items()):
                try:
                    reply = await self._post_info(
                        {"type": "orderStatus", "user": self._account, "oid": tracked.cloid},
                        weight=_INFO_WEIGHT_LIGHT,
                    )
                    if reply.get("status") != "order":
                        diag.count(_MODULE, "reconcile_mismatch")
                        self._queue.put_nowait(
                            log_event(
                                "hyperliquid",
                                "warning",
                                f"order {client_id} is unknown to the exchange after a reconnect",
                            )
                        )
                        continue
                    event = wire.decode_order_update(reply["order"], now_ns(), self._index)
                except (AdapterError, wire.WireError, KeyError, AttributeError) as exc:
                    diag.record_error(_MODULE, "reconcile", exc)
                    continue
                if isinstance(event, OrderEvent) and event.state is not tracked.state:
                    diag.count(_MODULE, "reconcile_mismatch")
                    self._emit(event)

    async def events(self) -> AsyncIterator[Event]:
        """Order, fill and log events until ``close``."""
        while True:
            item = await self._queue.get()
            if item is _CLOSED:
                self._queue.put_nowait(_CLOSED)
                return
            if isinstance(item, _Failure):
                raise item.error
            yield item

    # ------------------------------------------------------------------------ requests
    async def _post_info(self, body: dict[str, Any], *, weight: int = _INFO_WEIGHT_DEFAULT) -> Any:
        try:
            return await asyncio.to_thread(self._api.info, body, weight=weight)
        except AdapterError as exc:
            raise _explain(exc) from None

    async def _post_action(self, action: dict[str, Any], *, weight: int = 1) -> dict[str, Any]:
        """Sign ``action`` (L1 signing) and POST it; returns the decoded response."""
        assert self._key is not None
        now_ms = time.time_ns() // 1_000_000
        nonce = self._nonces.next(now_ms)
        expires = None if self._ttl_ms is None else now_ms + self._ttl_ms
        signature = wire.sign_l1_action(
            self._key,
            action,
            nonce,
            mainnet=self._mainnet,
            vault_address=self._vault,
            expires_after=expires,
        )
        payload = wire.exchange_payload(
            action, nonce, signature, vault_address=self._vault, expires_after=expires
        )
        try:
            reply = await asyncio.to_thread(self._api.exchange, payload, weight=weight)
        except AdapterError as exc:
            raise _explain(exc) from None
        if not isinstance(reply, dict):
            raise _http.InvalidResponse("hyperliquid /exchange returned an unexpected payload")
        if reply.get("status") == "err":
            text = str(reply.get("response"))
            hint = ""
            if "does not exist" in text or "Must deposit" in text:
                hint = (
                    " (the signer is not a registered user or API wallet of this network: check "
                    "the private key, the account address and that the account has deposited)"
                )
            raise AdapterError(f"hyperliquid refused the action: {text}{hint}")
        return reply

    def _lookup(self, instrument: str) -> wire.AssetInfo:
        venue, symbol = split_instrument(instrument)
        if venue != VENUE:
            raise AdapterError(f"instrument {instrument!r} is not a {VENUE} instrument")
        try:
            return self._assets[wire.coin_of(symbol)]
        except KeyError:
            raise AdapterError(f"hyperliquid has no perpetual {symbol!r}") from None

    def _reject(self, order: OrderRequest, reason: str, code: str = "") -> OrderEvent:
        ts = now_ns()
        return OrderEvent(
            ts_event=ts,
            ts_init=ts,
            client_order_id=order.client_order_id,
            instrument=order.instrument,
            state=OrderState.REJECTED,
            side=order.side,
            quantity=order.quantity,
            order_type=order.order_type.lower(),
            price=order.price,
            reason=reason,
            reason_code=code,
        )

    async def _all_mids(self) -> Mapping[str, Any]:
        """``allMids``, reused for ``mid_ttl_s`` seconds: every sell, reduce-only and market order
        needs a mid, and one request per order would delay the quote that follows it."""
        cached = self._mids
        now = time.monotonic()
        if cached is not None and now - cached[0] < self._mid_ttl_s:
            return cached[1]
        mids = await self._post_info({"type": "allMids"}, weight=_INFO_WEIGHT_LIGHT)
        if isinstance(mids, Mapping):
            self._mids = (now, mids)
        return mids

    async def _mid(self, item: wire.AssetInfo) -> Decimal:
        """Current mid price from ``allMids``; ``AdapterError`` when none is known."""
        mids = await self._all_mids()
        try:
            mid = Decimal(str(mids[item.coin]))
        except (KeyError, TypeError, ArithmeticError):
            raise AdapterError(f"hyperliquid has no mid price for {item.coin}") from None
        if not mid.is_finite() or mid <= 0:
            raise AdapterError(f"hyperliquid has no usable mid price for {item.coin}")
        return mid

    def _market_price(self, item: wire.AssetInfo, side: Side, mid: Decimal) -> Decimal:
        factor = 1 + self._slippage if side is Side.BUY else 1 - self._slippage
        return _round_price(mid * factor, item.sz_decimals)

    async def submit(self, order: OrderRequest) -> None:
        self._require_connected()
        try:
            item = self._lookup(order.instrument)
            kind = order.order_type.lower()
            if kind not in ("limit", "market"):
                raise ValueError(
                    f"order type {order.order_type!r} is not supported; use limit or market"
                )
            if item.delisted:
                raise ValueError(f"{item.coin} is delisted")
            if is_post_only(order) and kind != "limit":
                raise ValueError("a post-only order must be a limit order")
            price = order.price
            tif = "Ioc"
            reduce_only = is_reduce_only(order)
            mid: Decimal | None = None
            if kind == "market":
                try:
                    mid = await self._mid(item)
                    price = self._market_price(item, order.side, mid)
                except (AdapterError, ArithmeticError) as exc:  # before anything is signed
                    raise AdapterError(
                        f"hyperliquid: no market price for {order.client_order_id} ({exc}); the "
                        "order was not sent"
                    ) from None
            else:
                if price is None:
                    raise ValueError("a limit order needs a price")
                tif = wire.tif_of(order.time_in_force)
                if is_post_only(order):
                    if tif == "Ioc":
                        raise ValueError("a post-only order rests: time_in_force 'ioc'")
                    tif = wire.tif_of("post_only")
                if self.max_order_notional is not None and (order.side is Side.SELL or reduce_only):
                    try:  # the cap needs the market: a low sell fills against the bids
                        mid = await self._mid(item)
                    except AdapterError as exc:
                        raise ValueError(
                            f"max_order_notional cannot be checked without a market price: {exc}"
                        ) from None
            self._check_notional(order, price, mid, reduce_only)
            problem = wire.price_error(price, item.sz_decimals) or wire.size_error(
                order.quantity, item.sz_decimals
            )
            if problem:
                raise ValueError(problem)
            cloid = self._index.register(order.client_order_id)
            action = wire.order_action(
                [
                    wire.order_wire(
                        item.asset,
                        order.side is Side.BUY,
                        price,
                        order.quantity,
                        tif=tif,
                        reduce_only=reduce_only,
                        cloid=cloid,
                    )
                ]
            )
        except ValueError as exc:
            diag.count(_MODULE, "rejects")
            self._queue.put_nowait(self._reject(order, str(exc)))
            return
        self._tracked[order.client_order_id] = _Tracked(item.coin, cloid)
        diag.count(_MODULE, "orders_submitted")
        try:
            with _SUBMIT:
                reply = await self._post_action(action)
        except (_http.TransportError, _http.InvalidResponse) as exc:
            # timeout, reset, HTTP 5xx or an unreadable success: the order may be live
            raise UnknownOutcome(
                f"hyperliquid: submit of {order.client_order_id} has an unknown outcome (it may "
                f"have been accepted): {exc}"
            ) from None
        except AdapterError:  # the exchange refused it, or it was never sent
            self._tracked.pop(order.client_order_id, None)
            self._index.retire(order.client_order_id)
            raise
        try:
            (result,) = wire.parse_order_response(reply, 1)
        except wire.WireError as exc:  # an answer we cannot read: the order may be live
            raise UnknownOutcome(f"{_wrap(exc)} (the order may have been accepted)") from None
        if result.kind == "error":
            self._tracked.pop(order.client_order_id, None)
            self._index.retire(order.client_order_id)
            diag.count(_MODULE, "rejects")
            answer = wire.error_answer(result.error, tif, kind)
            self._queue.put_nowait(self._reject(order, result.error, answer))
            return
        if result.oid is not None:
            tracked = self._tracked.get(order.client_order_id)
            if tracked is not None:  # the stream may already have closed the order
                tracked.oid = result.oid
            for event in self._ufeed.bind(result.oid, order.client_order_id):
                self._emit(event)

    def _check_notional(
        self, order: OrderRequest, price: Decimal, mid: Decimal | None, reduce_only: bool
    ) -> None:
        """Refuse an order above ``max_order_notional`` before anything is signed.

        The order is valued at the worst price it can execute at: a buy at its limit (or the
        slipped market price), a sell and any reduce-only order at the larger of its price and the
        current mid, because a sell priced below the market still fills at the bids.
        """
        if self.max_order_notional is None:
            return
        worst = price
        if order.side is Side.SELL or reduce_only:
            if mid is None:  # never wave an order through on a missing reference price
                raise ValueError("max_order_notional cannot be checked without a market price")
            worst = max(price, mid)
        if order.quantity * worst > self.max_order_notional:
            raise ValueError(
                f"notional {order.quantity * worst} (at {worst}) exceeds max_order_notional "
                f"{self.max_order_notional}"
            )

    async def cancel(self, client_order_id: str) -> None:
        self._require_connected()
        tracked = self._tracked.get(client_order_id)
        if tracked is None:
            raise AdapterError(
                f"cancel {client_order_id!r}: unknown order (not submitted through this broker "
                "and not seen in open_orders())"
            )
        item = self._assets.get(tracked.coin)
        if item is None:
            raise AdapterError(f"cancel {client_order_id!r}: hyperliquid has no {tracked.coin}")
        with _CANCEL:
            reply = await self._post_action(
                wire.cancel_by_cloid_action([(item.asset, tracked.cloid)])
            )
        try:
            (error,) = wire.parse_cancel_response(reply, 1)
        except wire.WireError as exc:
            raise _wrap(exc) from None
        if error:
            raise AdapterError(f"hyperliquid cancel of {client_order_id!r} failed: {error}")

    def restore_orders(self, orders: Sequence[RestoredOrder]) -> None:
        """Track the orders an earlier run left working: their ``cloid`` (derived from the
        client id) and ``oid`` resolve their fills and updates to the client id, and ``cancel``
        addresses them."""
        for order in orders:
            venue, symbol = split_instrument(order.instrument)
            if venue != VENUE:
                raise ValueError(
                    f"restored order {order.client_order_id}: instrument {order.instrument!r} is "
                    f"not a {VENUE} instrument"
                )
            tracked = _Tracked(wire.coin_of(symbol), self._index.register(order.client_order_id))
            if order.venue_order_id:
                if not order.venue_order_id.isdigit():
                    raise ValueError(
                        f"restored order {order.client_order_id}: venue order id "
                        f"{order.venue_order_id!r} is not a Hyperliquid oid"
                    )
                tracked.oid = int(order.venue_order_id)
                self._index.bind_oid(tracked.oid, order.client_order_id)
            self._tracked[order.client_order_id] = tracked

    async def cancel_all(self, instrument: str | None = None) -> None:
        """Cancel every open order (of ``instrument`` if given), found through ``open_orders``."""
        self._require_connected()
        rows = await self._post_info({"type": "frontendOpenOrders", "user": self._account})
        coin = None if instrument is None else self._lookup(instrument).coin
        cancels = [
            (self._assets[row["coin"]].asset, int(row["oid"]))
            for row in rows
            if row["coin"] in self._assets and (coin is None or row["coin"] == coin)
        ]
        failed: list[str] = []
        for start in range(0, len(cancels), 100):  # every batch is sent, whatever the others did
            chunk = cancels[start : start + 100]
            try:
                with _CANCEL:
                    reply = await self._post_action(
                        wire.cancel_action(chunk), weight=1 + len(chunk) // 40
                    )
                errors = wire.parse_cancel_response(reply, len(chunk))
            except (AdapterError, wire.WireError) as exc:
                failed.extend([str(exc)] * len(chunk))
                continue
            # an order already cancelled or filled is what cancel_all wants: not a failure
            failed.extend(e for e in errors if e and not _already_gone(e))
        if failed:
            raise AdapterError(
                f"hyperliquid cancel_all: {len(failed)} of {len(cancels)} cancels failed "
                f"(first: {failed[0]})"
            )

    async def order_status(self, order: OrderRequest) -> OrderEvent | None:
        """The exchange's report of ``order`` (``orderStatus`` by ``cloid``), or ``None`` when
        it has no such order.  What the runtime asks after a submit whose outcome is unknown."""
        self._require_connected()
        cloid = self._index.register(order.client_order_id)
        reply = await self._post_info(
            {"type": "orderStatus", "user": self._account, "oid": cloid},
            weight=_INFO_WEIGHT_LIGHT,
        )
        if not isinstance(reply, dict):
            raise AdapterError("hyperliquid orderStatus: unexpected payload")
        if reply.get("status") != "order":
            return None
        try:
            event = wire.decode_order_update(reply["order"], now_ns(), self._index)
        except (wire.WireError, KeyError) as exc:
            raise AdapterError(f"hyperliquid orderStatus: unexpected order ({exc!r})") from None
        if not isinstance(event, OrderEvent):
            raise AdapterError(
                f"hyperliquid orderStatus of {order.client_order_id}: {event.message}"
            )
        return event

    async def schedule_cancel(self, at_ms: int | None) -> None:
        """Cancel all orders at ``at_ms`` (epoch ms, at least 5 s ahead); ``None`` clears it.  The
        exchange allows 10 *triggers* a UTC day (a deadline that passed and cancelled); moving
        the deadline forward does not count."""
        self._require_connected()
        await self._post_action(wire.schedule_cancel_action(at_ms))

    async def dead_man(self, seconds: float | None, instruments: Sequence[str] = ()) -> None:
        """Dead man's switch: the exchange cancels every open order of the account ``seconds``
        from now unless this is called again; ``None`` clears it.  Call it as a heartbeat (a third
        of ``seconds`` is a good interval).  ``instruments`` is unused: the switch is per
        account."""
        if seconds is None:
            await self.schedule_cancel(None)
            return
        if seconds < _MIN_DEAD_MAN_S:
            raise ValueError(f"dead man countdown must be at least {_MIN_DEAD_MAN_S:g} seconds")
        await self.schedule_cancel(int(time.time() * 1000 + seconds * 1000))

    # --------------------------------------------------------------------------- reads
    async def open_orders(self) -> list[OrderEvent]:
        """Open orders from the exchange as ``OrderEvent`` snapshots (also teaches ``cancel``
        the orders of earlier runs)."""
        self._require_connected()
        rows = await self._post_info({"type": "frontendOpenOrders", "user": self._account})
        try:
            events = wire.decode_open_orders(rows, now_ns(), self._index)
        except wire.WireError as exc:
            raise _wrap(exc) from None
        diag.gauge(_MODULE, "open_orders", len(events))
        seen = set()
        for event, row in zip(events, rows, strict=True):
            seen.add(event.client_order_id)
            if event.client_order_id not in self._tracked and row["coin"] in self._assets:
                cloid = str(row.get("cloid") or "")
                if cloid:
                    tracked = _Tracked(row["coin"], cloid)
                    tracked.oid = int(row["oid"])
                    tracked.state = event.state
                    self._tracked[event.client_order_id] = tracked
        missing = [c for c, t in self._tracked.items() if c not in seen and t.oid is not None]
        if missing:
            diag.count(_MODULE, "reconcile_mismatch", len(missing))
        return events

    async def _state(self) -> dict[str, Any]:
        state = await self._post_info(
            {"type": "clearinghouseState", "user": self._account}, weight=_INFO_WEIGHT_LIGHT
        )
        if not isinstance(state, dict):
            raise AdapterError("hyperliquid clearinghouseState: unexpected payload")
        return state

    async def account(self) -> AccountEvent:
        """USDC equity, wallet cash, withdrawable (buying power) and margin used."""
        self._require_connected()
        try:
            return wire.decode_account(await self._state(), now_ns())
        except wire.WireError as exc:
            raise _wrap(exc) from None

    async def positions(self) -> list[PositionEvent]:
        """Open perpetual positions (signed quantity, entry price)."""
        self._require_connected()
        try:
            return wire.decode_positions(await self._state(), now_ns())
        except wire.WireError as exc:
            raise _wrap(exc) from None

    @staticmethod
    def selftest() -> list[str]:
        """Offline checks of signing, request building and the mainnet gate; returns problems."""
        problems = [f"wire: {p}" for p in wire.selftest()]

        def check(name: str, ok: bool) -> None:
            if not ok:
                problems.append(name)

        index = wire.OrderIndex()
        check(
            "0x+32 hex client id is its own cloid",
            index.register("0x" + "ab" * 16) == "0x" + "ab" * 16,
        )
        cloid = index.register("S1-000001")
        check(
            "client id -> cloid is stable and reversible",
            cloid == index.register("S1-000001") and index.resolve(cloid, None) == "S1-000001",
        )
        order = wire.order_action(
            [wire.order_wire(1, True, Decimal("100"), Decimal("100"), tif="Gtc")]
        )
        signature = wire.sign_l1_action(
            "0x0123456789012345678901234567890123456789012345678901234567890123",
            order, 0, mainnet=True,
        )  # fmt: skip
        check(
            "order signature equals the SDK vector (tests/signing_test.py, mainnet)",
            signature["r"] == "0xd65369825a9df5d80099e513cce430311d7d26ddf477f5b3a33d2806b100d78e"
            and signature["s"]
            == "0x2b54116ff64054968aa237c20ca9ff68000f977c93289157748a3162b6ea940e"
            and signature["v"] == 28,
        )
        try:
            HyperliquidBroker(network="mainnet", max_order_notional=100)
        except AdapterError:
            pass
        else:
            if os.environ.get("VIETQUANT_ALLOW_MAINNET") != "1":
                problems.append("mainnet is not gated by VIETQUANT_ALLOW_MAINNET")
        if os.environ.get("VIETQUANT_ALLOW_MAINNET") == "1":
            try:
                HyperliquidBroker(network="mainnet")
            except AdapterError:
                pass
            else:
                problems.append("mainnet without max_order_notional was accepted")
        user = wire.HyperliquidUserFeed(index)
        fill = {
            "coin": "BTC", "px": "100", "sz": "1", "side": "B", "time": 1700000000000,
            "oid": 5, "crossed": False, "fee": "-0.01", "tid": 9, "cloid": cloid,
        }  # fmt: skip
        events = user.feed(
            {"channel": "userFills", "data": {"isSnapshot": False, "user": "0x0", "fills": [fill]}},
            1,
        )
        got = events[0] if events else None
        check(
            "a maker fill with a rebate keeps its negative fee",
            isinstance(got, FillEvent)
            and got.fee == Decimal("-0.01")
            and got.liquidity == "maker"
            and got.client_order_id == "S1-000001",
        )
        return problems
