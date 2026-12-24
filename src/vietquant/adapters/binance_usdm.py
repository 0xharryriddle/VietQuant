"""Binance USDⓈ-M futures: keyless market data and a futures broker (testnet by default).

``BinanceUsdmData`` uses only public endpoints.  Four channels, mapped to the routed WebSocket
endpoints of ``wss://fstream.binance.com`` (the legacy unrouted URLs were retired on 2026-04-23):

* ``trades``: ``aggTrade`` on ``/market``.  The futures API has no raw ``trade`` stream, and
  ``aggTrade`` is what the venue publishes: fills with the same price and taking side within
  100 ms are one tick (``trade_id`` is the aggregate id ``a``).
* ``quotes``: ``bookTicker`` on ``/public``; it carries an exchange time (``T``).
* ``book``: ``depth@100ms`` on ``/public`` with the documented REST-snapshot procedure and gap
  detection through ``pu`` (:class:`~vietquant.adapters.binance_usdm_wire.UsdmBookSync`).  Every
  gap and every reconnect emits a ``LogEvent`` and a fresh ``BookSnapshot``.
* ``funding``: ``markPrice@1s`` on ``/market`` -> ``FundingEvent`` with mark and index price, the
  current funding rate, the next funding time, and the interval from ``GET /fapi/v1/fundingInfo``.

REST: ``bars`` (klines), ``funding_history`` (settled ``FundingEvent``), ``rules`` and
``symbol_info`` (``PRICE_FILTER``, ``LOT_SIZE``, ``MIN_NOTIONAL`` of ``exchangeInfo``).

``BinanceUsdmBroker`` trades on the futures demo (testnet) host by default.  ``network="mainnet"``
raises unless the environment has ``VIETQUANT_ALLOW_MAINNET=1`` and the broker got a positive
``max_order_notional``; the cap is checked before any request is signed.  Orders and reads are
HMAC-SHA256 signed REST calls; order, fill, position and account events come from the user data
stream (``listenKey`` with a keepalive).

Wire decoding, the book state machine and the request builders are sans-IO in
``vietquant.adapters.binance_usdm_wire``; this module does the I/O and the diagnostics around it.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import replace
from datetime import datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from vietquant import diagnostics as diag
from vietquant.adapters import _http
from vietquant.adapters import binance_usdm_wire as wire
from vietquant.adapters._crypto import (
    bars_table,
    check_interval,
    check_window,
    decode_decimal,
    from_ms,
    log_event,
    merge,
    now_ns,
)
from vietquant.adapters.base import (
    AdapterError,
    OrderRequest,
    ProviderInfo,
    RestoredOrder,
    UnknownOutcome,
    credential,
)
from vietquant.adapters.binance import parse_error
from vietquant.adapters.binance_usdm_wire import (
    CHANNELS,
    INTERVALS,
    SNAPSHOT_LIMITS,
    VENUE,
    UsdmBookSync,
    normalize_symbol,
    order_params,
    signed_query,
)
from vietquant.core.domain import Side
from vietquant.runtime.events import (
    NO_MATCH,
    WOULD_TAKE,
    AccountEvent,
    Event,
    FillEvent,
    FundingEvent,
    OrderEvent,
    OrderState,
    PositionEvent,
    QuoteTick,
    instrument_id,
    split_instrument,
)

if TYPE_CHECKING:
    from vietquant.markets.base import MarketRules
    from vietquant.tables import Table

_KLINE_LIMIT = 1000  # docs: max 1500; weight 5 up to 1000 rows, 10 above
_FUNDING_LIMIT = 1000  # docs: max 1000; limit > 200 shares a 100/5min/IP limit
_RETRY_SNAPSHOTS = 5

_SNAPSHOT_FETCH = diag.probe(__name__, "snapshot_fetch")
_SUBMIT_ACK = diag.probe(__name__, "submit_ack")
_REST = diag.probe(__name__, "rest")

#: Hosts per network (general-info page: "Testnet API Information").  ``/private`` is the routed
#: user-data path of the WebSocket base (User Data Streams page).
NETWORKS: dict[str, dict[str, Any]] = {
    "testnet": {
        "rest": "https://demo-fapi.binance.com",
        "ws": "wss://demo-fstream.binance.com",
        "env": ("BINANCE_USDM_TESTNET_API_KEY", "BINANCE_USDM_TESTNET_API_SECRET"),
    },
    "mainnet": {
        "rest": "https://fapi.binance.com",
        "ws": "wss://fstream.binance.com",
        "env": ("BINANCE_USDM_API_KEY", "BINANCE_USDM_API_SECRET"),
    },
}
#: Hosts named by the pages read on 2026-12-08: mainnet (General info, WebSocket Connect) and
#: testnet / demo (General info; the catalog's endpoint list).  Anything else is unknown.
MAINNET_HOSTS = frozenset({"fapi.binance.com", "fstream.binance.com"})
TESTNET_HOSTS = frozenset(
    {
        "demo-fapi.binance.com",
        "demo-fstream.binance.com",
        "testnet.binancefuture.com",
        "stream.binancefuture.com",
    }
)
#: Worst-case price move of a market order: ``PERCENT_PRICE`` ``multiplierUp`` of BTCUSDT and
#: ETHUSDT was 1.03 (``exchangeInfo`` captured 2026-12-08), ``marketTakeBound`` 0.03.
_MARKET_SLIPPAGE = Decimal("0.03")
_ALLOW_MAINNET = "VIETQUANT_ALLOW_MAINNET"
#: HTTP 4xx codes that mean "the request itself is wrong" and not "the order was refused".
_NOT_REJECTIONS = {-1002, -1003, -1015, -1021, -1022, -1099, -2014, -2015}
#: Refusals that are the order's own conditions (error codes page, "50xx"): -5021
#: FOK_ORDER_REJECT (a FOK order that cannot fill at once), -5022 GTX_ORDER_REJECT (a post-only
#: order that would take liquidity).  ``OrderEvent.reason_code``.
_ORDER_ANSWERS = {-5021: NO_MATCH, -5022: WOULD_TAKE}
_CLOSED = object()
_KEEP_FINISHED = 1000  # finished orders whose symbol the broker still remembers
_KEEP_ORDER_IDS = 4096  # venue order id -> client order id pairs kept for missed-fill recovery
_TRADES_LIMIT = 1000  # userTrades: default 500, max 1000
_TRADES_PAGES = 10
_ORDER_NOT_FOUND = -2013  # GET /fapi/v1/order: "Order does not exist."
_MIN_DEAD_MAN_S = 10.0  # countdownCancelAll is checked on a coarse clock: no tight deadlines


class _Failure:
    """Queue item that makes ``events()`` raise: the user stream gave up."""

    __slots__ = ("error",)

    def __init__(self, error: AdapterError) -> None:
        self.error = error


def check_network(network: str, env: Mapping[str, str], max_order_notional: Decimal | None) -> None:
    """The mainnet gate: raises ``AdapterError`` unless the network may trade.

    ``testnet`` always passes.  ``mainnet`` needs ``VIETQUANT_ALLOW_MAINNET=1`` in ``env`` and a
    positive ``max_order_notional``.
    """
    if network not in NETWORKS:
        raise AdapterError(f"network must be 'testnet' or 'mainnet', not {network!r}")
    if network == "testnet":
        return
    if env.get(_ALLOW_MAINNET) != "1":
        raise AdapterError(
            f"mainnet trading is off: set {_ALLOW_MAINNET}=1 to allow it (real money), and pass "
            "a positive max_order_notional"
        )
    if max_order_notional is None or not max_order_notional > 0:
        raise AdapterError("mainnet trading needs a positive max_order_notional")


def check_hosts(network: str, *urls: str) -> None:
    """Fail closed: the hosts must agree with ``network``.

    A documented mainnet host (or an unknown one) is only allowed with ``network="mainnet"``,
    where :func:`check_network` has applied the gate; with ``network="testnet"`` only the
    documented testnet / demo hosts pass.  Schemes must be ``https`` or ``wss``.
    """
    for url in urls:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
        if parts.scheme not in ("https", "wss"):
            raise AdapterError(f"{url!r}: use an https:// or wss:// URL")
        if network != "mainnet" and host not in TESTNET_HOSTS:
            kind = "a mainnet host" if host in MAINNET_HOSTS else "not a documented testnet host"
            raise AdapterError(
                f"host {host!r} is {kind}: network='testnet' only talks to "
                f"{sorted(TESTNET_HOSTS)}; use network='mainnet' (VIETQUANT_ALLOW_MAINNET=1 and "
                "max_order_notional) for real-money hosts"
            )


# ----------------------------------------------------------------------------- data provider
class BinanceUsdmData:
    """Public Binance USD-M data.  ``bars`` and the REST reads block; ``stream`` is async."""

    info = ProviderInfo(
        name="binance-usdm",
        title="Binance USDⓈ-M futures (public market data)",
        markets=("crypto.perp",),
        data=True,
        streaming=True,
        trading=False,
        paper_trading=False,
        requires_key=False,
        free_tier=(
            "Keyless public REST and WebSocket; REST weight limit 2400/minute/IP (exchangeInfo "
            "rateLimits), WebSocket 1024 streams per connection and 10 incoming messages/s, "
            "connections last 24h"
        ),
        terms_url="https://www.binance.com/en/terms",
        docs_url="https://developers.binance.com/en/docs/products/derivatives-trading-usds-futures/general-info",
        extras=("live",),
        verified=(
            "2026-12-08: public klines, fundingRate, fundingInfo, exchangeInfo, depth snapshots "
            "and the routed WebSocket endpoints (/public depth@100ms + bookTicker, /market "
            "aggTrade + markPrice@1s) for BTCUSDT and ETHUSDT for 100 s with REST snapshot sync "
            "and no unexplained gap; binance.com blocks some countries (HTTP 451)"
        ),
        notes=(
            "trades are aggTrade (the futures API has no raw trade stream)",
            "funding events carry mark/index price and the next funding time; open_interest is "
            "None (the mark price stream does not send it)",
            "fees in the crypto.perp rules are the market profile's default, not read from "
            "the venue",
        ),
    )

    def __init__(
        self,
        *,
        base_url: str = "https://fapi.binance.com",
        ws_url: str = "wss://fstream.binance.com",
        bar_interval: str = "1m",
        depth_interval_ms: int = 100,
        snapshot_limit: int = 1000,
        requests_per_second: float = 10.0,
    ) -> None:
        check_interval(bar_interval, INTERVALS, "binance-usdm")
        if depth_interval_ms not in (100, 250, 500):
            raise ValueError("depth_interval_ms must be 100, 250 or 500")
        if snapshot_limit not in SNAPSHOT_LIMITS:
            raise ValueError(f"snapshot_limit must be one of {SNAPSHOT_LIMITS}")
        self._base = base_url.rstrip("/")
        self._ws = ws_url.rstrip("/")
        self.bar_interval = bar_interval
        self.depth_interval_ms = depth_interval_ms
        self.snapshot_limit = snapshot_limit
        self._limiter = _http.RateLimiter(requests_per_second)

    # ------------------------------------------------------------------------------- REST
    def _get(self, path: str, params: Mapping[str, Any] | None = None) -> Any:
        started = time.perf_counter_ns()
        try:
            return _http.get_json(f"{self._base}{path}", params=params, limiter=self._limiter)
        finally:
            _REST.observe(time.perf_counter_ns() - started)

    def bars(self, symbol: str, interval: str, start: datetime, end: datetime) -> Table:
        """Closed bars with ``start <= bar close <= end``, oldest first (pages of 1000)."""
        sym = normalize_symbol(symbol)
        seconds = check_interval(interval, INTERVALS, "binance-usdm")
        start_ms, end_ms = check_window(start, end)
        step = seconds * 1000
        horizon = min(end_ms, now_ns() // 1_000_000)  # a bar closing in the future is not final
        cursor = max(0, start_ms - step)  # openTime of the first bar that can close >= start
        last_open = end_ms - step
        rows = []
        while cursor <= last_open:
            page = self._get(
                "/fapi/v1/klines",
                {
                    "symbol": sym,
                    "interval": interval,
                    "startTime": cursor,
                    "endTime": last_open,
                    "limit": _KLINE_LIMIT,
                },
            )
            if not isinstance(page, list):
                raise AdapterError(f"klines {sym}: expected a list, got {type(page).__name__}")
            if not page:
                break
            for row in page:
                close_ms, *ohlcv = wire.parse_kline_row(row)
                if start_ms <= close_ms <= horizon:
                    rows.append((from_ms(close_ms), *(float(v) for v in ohlcv)))
            next_cursor = int(page[-1][0]) + 1
            if next_cursor <= cursor:
                raise AdapterError(f"klines {sym}: pagination made no progress at {cursor}")
            cursor = next_cursor
            if len(page) < _KLINE_LIMIT:
                break
        return bars_table(sym, rows)

    def funding_intervals(self) -> dict[str, int]:
        """``{symbol: funding interval in ns}`` from ``GET /fapi/v1/fundingInfo``.

        The endpoint lists symbols whose cap, floor or interval was adjusted; others are not in it
        (use ``wire.DEFAULT_FUNDING_INTERVAL_NS``).  BTCUSDT and ETHUSDT were listed with 8 hours
        on 2026-12-08.
        """
        rows = self._get("/fapi/v1/fundingInfo")
        if not isinstance(rows, list):
            raise AdapterError(f"fundingInfo: expected a list, got {type(rows).__name__}")
        return wire.parse_funding_info(rows)

    def funding_history(self, symbol: str, start: datetime, end: datetime) -> list[FundingEvent]:
        """Settled funding rates with ``start <= fundingTime <= end``, oldest first.

        Each event has ``settled=True``, the rate paid, the mark price at settlement and
        ``interval_ns`` from :meth:`funding_intervals`.  Pages of 1000 rows.
        """
        sym = normalize_symbol(symbol)
        start_ms, end_ms = check_window(start, end)
        intervals = self.funding_intervals()
        out: dict[int, FundingEvent] = {}
        cursor = start_ms
        while cursor <= end_ms:
            page = self._get(
                "/fapi/v1/fundingRate",
                {"symbol": sym, "startTime": cursor, "endTime": end_ms, "limit": _FUNDING_LIMIT},
            )
            if not isinstance(page, list):
                raise AdapterError(f"fundingRate {sym}: expected a list")
            if not page:
                break
            for event in wire.decode_funding_history(page, now_ns(), intervals):
                out[event.ts_event] = event
            next_cursor = int(page[-1]["fundingTime"]) + 1
            if next_cursor <= cursor:
                raise AdapterError(f"fundingRate {sym}: pagination made no progress at {cursor}")
            cursor = next_cursor
            if len(page) < _FUNDING_LIMIT:
                break
        return [out[key] for key in sorted(out)]

    def book_ticker(self, symbol: str) -> QuoteTick:
        """Best bid and ask with sizes (``GET /fapi/v1/ticker/bookTicker``, weight 2 for one
        symbol).  ``ts_event`` is the venue's transaction time."""
        sym = normalize_symbol(symbol)
        row = self._get("/fapi/v1/ticker/bookTicker", {"symbol": sym})
        try:
            return QuoteTick(
                ts_event=int(row["time"]) * 1_000_000,
                ts_init=now_ns(),
                instrument=instrument_id(VENUE, sym),
                bid=Decimal(row["bidPrice"]),
                bid_size=Decimal(row["bidQty"]),
                ask=Decimal(row["askPrice"]),
                ask_size=Decimal(row["askQty"]),
            )
        except (KeyError, TypeError, ValueError, ArithmeticError) as exc:
            raise AdapterError(f"bookTicker {sym}: unexpected payload ({exc!r})") from None

    def premium_index(self, symbol: str) -> FundingEvent:
        """Mark and index price with the latest funding rate and the next settlement
        (``GET /fapi/v1/premiumIndex``, weight 1 for one symbol).  ``rate`` is the predicted
        rate of the running interval (``settled=False``)."""
        sym = normalize_symbol(symbol)
        row = self._get("/fapi/v1/premiumIndex", {"symbol": sym})
        try:
            return FundingEvent(
                ts_event=int(row["time"]) * 1_000_000,
                ts_init=now_ns(),
                instrument=instrument_id(VENUE, sym),
                rate=Decimal(row["lastFundingRate"]),
                interval_ns=wire.DEFAULT_FUNDING_INTERVAL_NS,
                mark_price=Decimal(row["markPrice"]),
                index_price=Decimal(row["indexPrice"]),
                next_funding_ns=int(row["nextFundingTime"]) * 1_000_000,
            )
        except (KeyError, TypeError, ValueError, ArithmeticError) as exc:
            raise AdapterError(f"premiumIndex {sym}: unexpected payload ({exc!r})") from None

    def symbol_info(self, symbol: str) -> dict[str, Any]:
        """Tick size, lot step, min/max quantity, min notional and status from ``exchangeInfo``.

        The endpoint takes no symbol parameter and returns every contract (weight 1).
        """
        return wire.parse_symbol_info(self._get("/fapi/v1/exchangeInfo"), symbol)

    def rules(self, symbol: str) -> MarketRules:
        """``crypto.perp`` rules with this symbol's tick (``PRICE_FILTER``) and step (``LOT_SIZE``),
        the Regular tier's taker 5 bps and maker 2 bps (``vietquant.hft.fees``).

        ``max_order_quantity`` is the ``LOT_SIZE`` maximum; the minimum notional of
        ``MIN_NOTIONAL`` is added to the notes (it is not a field of ``MarketRules``).
        """
        import dataclasses

        from vietquant.markets.crypto import perpetual_for

        info = self.symbol_info(symbol)
        rules = perpetual_for(
            info["tick_size"],
            info["lot_size"],
            symbol=str(info["symbol"]),
            taker_bps=Decimal(5),
            maker_bps=Decimal(2),
        )
        return dataclasses.replace(
            rules,
            max_order_quantity=info["max_qty"],
            notes=(
                *rules.notes,
                f"Exchange filters: min quantity {info['min_qty']}, min notional "
                f"{info['min_notional']} (MIN_NOTIONAL), tick {info['tick_size']}, "
                f"step {info['lot_size']}; status {info['status']}.",
            ),
        )

    # ----------------------------------------------------------------------------- streaming
    def stream(self, symbols: Sequence[str], channels: Sequence[str]) -> AsyncIterator[Event]:
        """Live events.  ``channels``: ``trades``, ``quotes``, ``book`` and/or ``funding``."""
        if not symbols:
            raise ValueError("symbols must not be empty")
        unknown = [c for c in channels if c not in CHANNELS]
        if unknown or not channels:
            raise AdapterError(f"binance-usdm streams support {CHANNELS}; got {list(channels)}")
        syms = [normalize_symbol(s) for s in symbols]
        return self._stream(syms, list(dict.fromkeys(channels)))

    async def _stream(self, syms: list[str], channels: list[str]) -> AsyncIterator[Event]:
        public, market = wire.stream_names(syms, channels, depth_interval_ms=self.depth_interval_ms)
        intervals: dict[str, int] = {}
        if "funding" in channels:
            intervals = await asyncio.to_thread(self.funding_intervals)
        sources = []
        if public:
            url = wire.ws_stream_url(self._ws, "public", public)
            syncs = (
                {s: UsdmBookSync(instrument_id(VENUE, s)) for s in syms}
                if "book" in channels
                else {}
            )
            sources.append(self._socket("public", url, syncs, intervals))
        if market:
            url = wire.ws_stream_url(self._ws, "market", market)
            sources.append(self._socket("market", url, {}, intervals))
        async for event in merge(*sources):
            yield event

    async def _socket(
        self,
        name: str,
        url: str,
        syncs: dict[str, UsdmBookSync],
        intervals: dict[str, int],
    ) -> AsyncIterator[Event]:
        from vietquant.adapters._ws import RECONNECTED, stream_messages

        retries = dict.fromkeys(syncs, 0)
        async for message in stream_messages(url, decode=decode_decimal):
            if message is RECONNECTED:
                diag.count(__name__, "reconnects")
                for sync in syncs.values():
                    sync.reset()
                yield log_event(
                    "binance-usdm",
                    "warning",
                    f"{name} websocket reconnected; resyncing books"
                    if syncs
                    else f"{name} websocket reconnected; events in the gap are lost",
                )
                continue
            if isinstance(message, dict) and "code" in message and "data" not in message:
                raise AdapterError(
                    f"binance-usdm stream error {message.get('code')}: {message.get('msg')}"
                )
            unwrapped = wire.unwrap_stream(message)
            if unwrapped is None:
                continue  # subscription acknowledgements
            _, data = unwrapped
            ts_init = now_ns()
            diag.count(__name__, "messages")
            if data.get("e") == "depthUpdate":
                sync = syncs.get(str(data["s"]))
                if sync is None:
                    continue
                async for event in self._sync_book(sync, data, ts_init, retries):
                    yield event
                continue
            for event in wire.decode_market_message(data, ts_init, intervals):
                diag.gauge(__name__, "feed_lag_ns", ts_init - event.ts_event)
                yield event

    async def _sync_book(
        self,
        sync: UsdmBookSync,
        diff: Mapping[str, Any],
        ts_init: int,
        retries: dict[str, int],
    ) -> AsyncIterator[Event]:
        symbol = str(diff["s"])
        events, status = sync.feed(diff, ts_init)
        while status != "ok":
            retries[symbol] += 1
            if retries[symbol] > _RETRY_SNAPSHOTS:
                raise AdapterError(
                    f"binance-usdm {symbol}: book did not resync after {_RETRY_SNAPSHOTS} snapshots"
                )
            if status == "gap":
                yield log_event(
                    "binance-usdm",
                    "warning",
                    "order book sequence gap; resyncing from a REST snapshot",
                    symbol=symbol,
                    reason=sync.reason,
                    last_update_id=sync.last_id,
                    first_update_id=diff["U"],
                    previous_final_update_id=diff["pu"],
                )
            started = time.perf_counter_ns()
            snapshot = await asyncio.to_thread(
                _http.get_json,
                f"{self._base}/fapi/v1/depth",
                params={"symbol": symbol, "limit": self.snapshot_limit},
                limiter=self._limiter,
            )
            _SNAPSHOT_FETCH.observe(time.perf_counter_ns() - started)
            diag.count(__name__, "book_resyncs")
            # stamped with the diff that triggered the resync, not with the fetch time: replay
            # orders recordings by ts_init and must apply this snapshot before that diff
            yield sync.load_snapshot(snapshot, ts_init)
            events, status = sync.feed(diff, ts_init)
        retries[symbol] = 0
        for event in events:
            yield event

    async def close(self) -> None:  # stateless: streams stop when their consumer stops
        return None

    @staticmethod
    def selftest() -> list[str]:
        """Offline checks: the wire core, channel and stream validation, funding intervals."""
        problems = [f"wire: {p}" for p in wire.selftest()]
        data = BinanceUsdmData()
        for symbols, channels in (([], ["trades"]), (["BTCUSDT"], ["status"]), (["BTCUSDT"], [])):
            try:
                data.stream(symbols, channels)
            except (ValueError, AdapterError):
                continue
            problems.append(f"stream({symbols}, {channels}) should raise")
        try:
            BinanceUsdmData(depth_interval_ms=50)
            problems.append("depth_interval_ms=50 should raise")
        except ValueError:
            pass
        if wire.parse_funding_info([{"symbol": "X", "fundingIntervalHours": 4}]) != {
            "X": 4 * 3600 * 10**9
        }:
            problems.append("fundingInfo interval parsing")
        if not BinanceUsdmData.info.data or "crypto.perp" not in BinanceUsdmData.info.markets:
            problems.append("provider info")
        return problems


# ----------------------------------------------------------------------------- broker
class BinanceUsdmBroker:
    """Binance USD-M futures broker.  Testnet (demo) by default; one-way position mode only.

    Credentials come from the environment through ``credential()``: testnet
    ``BINANCE_USDM_TESTNET_API_KEY`` / ``BINANCE_USDM_TESTNET_API_SECRET``, mainnet
    ``BINANCE_USDM_API_KEY`` / ``BINANCE_USDM_API_SECRET``.

    ``connect`` syncs the clock offset, refuses an account in Hedge Mode (``reduceOnly`` cannot be
    sent there and positions are per side), starts a user data stream with a ``listenKey`` and
    a keepalive.  ``submit`` returns after Binance acknowledges the HTTP request; acceptance,
    fills and cancels arrive as events.  A refused order (filter, balance, bad symbol) becomes an
    ``OrderEvent`` ``REJECTED`` with the venue's code and message; authentication, clock and
    rate-limit errors raise ``AdapterError``.  A timeout, an HTTP 503 "Unknown error" (execution
    status unknown) or a success reply that cannot be read raises ``UnknownOutcome``: check
    orders and executions; do not resubmit blindly.  A failure before the order is posted (the
    mark price of the cap, the dead man's switch of a new symbol) raises a plain
    ``AdapterError`` that says the order was not sent.

    ``max_order_notional`` caps ``quantity x price`` at the worst expected price (a buy limit at its
    price, a sell limit at ``max(limit, mark)``, a market order at the mark plus 3 %) and is
    checked before signing; an order above it becomes a ``REJECTED`` event and is never sent, and
    one that cannot be priced raises.  ``base_url`` / ``ws_url`` must be documented testnet hosts
    unless ``network="mainnet"`` (see :func:`check_hosts`).  A mainnet broker's ``info`` says
    ``paper_trading=False``.

    After a gap in the user stream the fills of the gap are fetched (``userTrades``) per symbol,
    from the last trade id seen; for a symbol without one, from just after the first
    ``positions()`` snapshot after ``connect`` (the node seeds its ledger from it), so a trade
    that snapshot already holds is not reported again.  ``restore_orders`` adds the symbols of
    an earlier run's open orders to that recovery and to the dead man's switch.
    """

    info = ProviderInfo(
        name="binance-usdm-testnet",
        title="Binance USDⓈ-M futures broker (testnet by default)",
        markets=("crypto.perp",),
        data=False,
        streaming=True,
        trading=True,
        paper_trading=True,
        requires_key=True,
        free_tier="Free futures demo (testnet) trading with fake balances (demo.binance.com keys)",
        terms_url="https://www.binance.com/en/terms",
        docs_url="https://developers.binance.com/en/docs/products/derivatives-trading-usds-futures/general-info",
        env=NETWORKS["testnet"]["env"],
        extras=("live",),
        reduce_only=True,
        time_in_force=("gtc", "ioc", "fok"),
        post_only=True,
        verified=(
            "2026-12-08: request signing equals the documented example signature; the public "
            "testnet endpoints (time) answer. Order placement, account reads and the user data "
            "stream were NOT run (no testnet keys available)"
        ),
        notes=(
            "orders: market, limit; time_in_force gtc/ioc/fok/post_only (GTX); "
            "a reduce-only order (tag reduce_only 1/true/yes/on) sets reduceOnly=true; "
            "a post-only order (tag post_only) is sent as GTX",
            "one-way position mode only: connect() refuses Hedge Mode",
            "network='mainnet' needs VIETQUANT_ALLOW_MAINNET=1 and max_order_notional > 0",
        ),
    )

    def __init__(
        self,
        *,
        network: str = "testnet",
        max_order_notional: Decimal | int | float | str | None = None,
        base_url: str | None = None,
        ws_url: str | None = None,
        quote_currency: str = "USDT",
        recv_window_ms: int = 5000,
        keepalive_s: float = 1800.0,
    ) -> None:
        cap = None if max_order_notional is None else Decimal(str(max_order_notional))
        check_network(network, os.environ, cap)
        if not 1 <= recv_window_ms <= 60000:
            raise ValueError("recv_window_ms must be within 1..60000")
        if not keepalive_s > 0:
            raise ValueError("keepalive_s must be positive")
        config = NETWORKS[network]
        self._base = (base_url or config["rest"]).rstrip("/")
        self._ws_base = (ws_url or config["ws"]).rstrip("/")
        check_hosts(network, self._base, self._ws_base)
        if network == "mainnet":
            self.info = replace(type(self).info, paper_trading=False)
        self.network = network
        self.max_order_notional = cap
        self._env: tuple[str, str] = config["env"]
        self.quote_currency = quote_currency.upper()
        self._recv_window = recv_window_ms
        self._keepalive_s = keepalive_s
        self._key = ""
        self._secret = ""
        self._offset_ms = 0
        self._limiter = _http.RateLimiter(10.0)
        self._queue: asyncio.Queue[Any] = asyncio.Queue()
        self._task: asyncio.Task[None] | None = None
        self._ready: asyncio.Future[None] | None = None
        self._symbols: dict[str, str] = {}  # client_order_id -> symbol, finished ones pruned
        self._finished: OrderedDict[str, None] = OrderedDict()  # LRU of finished client ids
        self._order_ids: OrderedDict[str, str] = OrderedDict()  # venue order id -> client id
        self._unmapped: set[str] = set()  # order statuses already logged as unmapped
        self._traded: set[str] = set()  # symbols with an order or a fill (missed fills, countdown)
        self._last_trade: dict[str, int] = {}  # symbol -> highest trade id seen
        self._started_ms = 0
        self._seeded_ms = 0  # server time of the first positions() after connect; 0 = none yet
        self._dead_man_ms = 0  # countdownCancelAll time; 0 = off
        self._armed: set[str] = set()  # symbols with a running countdown
        self._recovery: set[asyncio.Task[None]] = set()
        self._label = f"binance-usdm-{network}"

    # ------------------------------------------------------------------------------ signing
    def _timestamp(self) -> int:
        return int(time.time() * 1000) + self._offset_ms

    def _signed(self, method: str, path: str, params: Mapping[str, str]) -> Any:
        query = signed_query(
            self._secret,
            params,
            timestamp_ms=self._timestamp(),
            recv_window_ms=self._recv_window,
        )
        started = time.perf_counter_ns()
        try:
            raw = _http.request(
                method,
                f"{self._base}{path}?{query}",
                headers={"X-MBX-APIKEY": self._key},
                limiter=self._limiter,
            )
        finally:
            _REST.observe(time.perf_counter_ns() - started)
        try:
            return json.loads(raw, parse_float=Decimal) if raw else None
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise _http.InvalidResponse(f"{method} {path} returned invalid JSON: {exc}") from None

    def _listen_key(self, method: str) -> str:
        """POST starts (or returns and extends) the key, PUT extends it (USER_STREAM: key only)."""
        raw = _http.request(
            method,
            f"{self._base}/fapi/v1/listenKey",
            headers={"X-MBX-APIKEY": self._key},
            limiter=self._limiter,
        )
        try:
            return str(json.loads(raw)["listenKey"])
        except (ValueError, KeyError, TypeError):
            raise AdapterError(f"{method} /fapi/v1/listenKey: unexpected response") from None

    def _explain(self, exc: AdapterError) -> AdapterError:
        status, code, message = parse_error(exc)
        hints = {
            -1021: "clock out of sync; connect() measures the offset, or raise recv_window_ms",
            -1022: f"signature rejected: check {self._env[1]}",
            -2014: f"API key format invalid: check {self._env[0]}",
            -2015: f"API key, IP or permissions rejected (use {self.network} keys)",
            -1003: "rate limit exceeded; slow down",
        }
        if status in (418, 429):
            return AdapterError(f"{self._label} rate limit (HTTP {status}); back off: {message}")
        if status == 503 and ("Unknown error" in message or code in (-1006, -1007)):
            return AdapterError(
                f"{self._label}: HTTP 503, execution status UNKNOWN (it may have succeeded): "
                f"check open_orders() before retrying: {message}"
            )
        if code in hints:
            return AdapterError(f"{self._label} error {code}: {hints[code]} ({message})")
        return exc

    # ------------------------------------------------------------------------------ lifecycle
    async def connect(self) -> None:
        self._key = credential(self._env[0]) or ""
        self._secret = credential(self._env[1]) or ""
        if self._task is not None:
            return
        server = await asyncio.to_thread(
            _http.get_json, f"{self._base}/fapi/v1/time", limiter=self._limiter
        )
        self._offset_ms = int(server["serverTime"]) - int(time.time() * 1000)
        self._started_ms = self._timestamp()
        self._seeded_ms = 0
        mode = await self._get("/fapi/v1/positionSide/dual")
        if isinstance(mode, dict) and mode.get("dualSidePosition") is True:
            raise AdapterError(
                f"{self._label}: the account is in Hedge Mode; this broker needs One-way Mode "
                "(reduceOnly and net positions). Change it in the Binance UI or with "
                "POST /fapi/v1/positionSide/dual"
            )
        loop = asyncio.get_running_loop()
        self._ready = loop.create_future()
        self._task = loop.create_task(self._run_user_stream())
        try:
            await asyncio.wait_for(asyncio.shield(self._ready), timeout=20)
        except TimeoutError:
            await self.close()
            raise AdapterError(f"{self._label}: user data stream connection timed out") from None
        except BaseException:
            await self.close()
            raise

    async def close(self) -> None:
        task, self._task = self._task, None
        recovery = list(self._recovery)
        for job in recovery:
            job.cancel()
        await asyncio.gather(*recovery, return_exceptions=True)
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            if self._key:
                try:
                    await asyncio.to_thread(self._listen_key, "DELETE")
                except AdapterError as exc:  # closing an expired key is not an error worth raising
                    diag.record_error(__name__, "close_listen_key", exc)
        self._queue.put_nowait(_CLOSED)

    # -------------------------------------------------------------------------- user stream
    def _put(self, *events: Event) -> None:
        for event in events:
            self._track(event)
            self._queue.put_nowait(event)

    def _track(self, event: Event) -> None:
        """Bookkeeping per event: trade ids (missed-fill recovery), venue order ids, and the
        pruning of an order's state once it finished."""
        if isinstance(event, FillEvent):
            symbol = split_instrument(event.instrument)[1]
            self._traded.add(symbol)
            if event.trade_id.isdigit():
                self._last_trade[symbol] = max(self._last_trade.get(symbol, 0), int(event.trade_id))
        elif isinstance(event, OrderEvent):
            if event.venue_order_id:
                self._order_ids[event.venue_order_id] = event.client_order_id
                self._order_ids.move_to_end(event.venue_order_id)
                while len(self._order_ids) > _KEEP_ORDER_IDS:
                    self._order_ids.popitem(last=False)
            if event.state.is_terminal:
                self._finished[event.client_order_id] = None
                self._finished.move_to_end(event.client_order_id)
                while len(self._finished) > _KEEP_FINISHED:  # late fills carry their own symbol
                    self._symbols.pop(self._finished.popitem(last=False)[0], None)

    def _gap(self, text: str) -> None:
        """Tell the runtime the user stream skipped time (it reconciles) and fetch the fills
        that fell into the gap."""
        self._put(log_event(self._label, "warning", text, state="reconnected"))
        task = asyncio.get_running_loop().create_task(self._recover_fills())
        self._recovery.add(task)
        task.add_done_callback(self._recovery.discard)

    async def _recover_fills(self) -> None:
        """After a user-stream gap: ``GET /fapi/v1/userTrades`` of every traded symbol since its
        last known trade id, emitted as fills (the OMS drops those it already booked)."""
        try:
            for symbol in sorted(self._traded | set(self._symbols.values())):
                await self._recover_symbol(symbol)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # never let recovery end the stream: reconcile is the backstop
            diag.record_error(__name__, "recover_fills", exc)
            self._put(log_event(self._label, "error", f"missed fills not recovered: {exc}"))

    async def _recover_symbol(self, symbol: str) -> None:
        last = self._last_trade.get(symbol)
        # Without a trade id of the symbol: the trades after the start snapshot (the node's
        # ledger already holds the ones up to it), or since connect when none was taken.
        start = self._seeded_ms + 1 if self._seeded_ms else self._started_ms
        for _ in range(_TRADES_PAGES):
            params = {"symbol": symbol, "limit": str(_TRADES_LIMIT)}
            if last is None:
                params["startTime"] = str(start)
            else:
                params["fromId"] = str(last + 1)
            rows = await self._get("/fapi/v1/userTrades", params) or []
            ts = now_ns()
            for row in sorted(rows, key=lambda r: int(r["id"])):
                client = await self._client_id_of(symbol, row["orderId"])
                if client is None:
                    self._put(
                        log_event(
                            self._label,
                            "warning",
                            f"trade {row['id']} of {symbol} belongs to an order this process "
                            "cannot name; reconciliation will adopt the position",
                        )
                    )
                    last = max(last or 0, int(row["id"]))
                    continue
                fill = wire.decode_user_trade(row, ts, client)
                self._put(fill)
                last = max(last or 0, int(row["id"]))
            diag.count(__name__, "recovered_fills", len(rows))
            if len(rows) < _TRADES_LIMIT:
                return

    async def _client_id_of(self, symbol: str, order_id: Any) -> str | None:
        client = self._order_ids.get(str(order_id))
        if client is not None:
            return client
        try:
            row = await self._get("/fapi/v1/order", {"symbol": symbol, "orderId": str(order_id)})
        except AdapterError:
            return None
        client = str((row or {}).get("clientOrderId") or "") or None
        if client is not None:
            self._order_ids[str(order_id)] = client
        return client

    async def _on_connect(self, ws: Any) -> None:
        if self._ready is not None and not self._ready.done():
            self._ready.set_result(None)

    async def _run_user_stream(self) -> None:
        attempts = 0
        while True:
            consume: asyncio.Task[None] | None = None
            keep: asyncio.Task[None] | None = None
            try:
                key = await asyncio.to_thread(self._listen_key, "POST")
                consume = asyncio.create_task(self._consume(key))
                keep = asyncio.create_task(self._keepalive())
                done, _ = await asyncio.wait({consume, keep}, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    task.result()  # raise what failed
                attempts = 0
                self._gap(
                    "user data stream restarted with a new listenKey; events in the gap are "
                    "lost, reconcile with open_orders() and positions()"
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                attempts += 1
                diag.record_error(__name__, "user_stream", exc)
                if self._ready is not None and not self._ready.done():
                    self._ready.set_exception(exc)
                    return
                self._put(log_event(self._label, "error", f"user stream error: {exc}"))
                if attempts >= 5:
                    self._put(log_event(self._label, "error", "user stream stopped"))
                    self._queue.put_nowait(
                        _Failure(
                            AdapterError(
                                f"{self._label}: user data stream stopped after {attempts} "
                                f"failed attempts (last: {exc})"
                            )
                        )
                    )
                    return
                await asyncio.sleep(min(30.0, 2.0**attempts))
            finally:
                pending = [t for t in (consume, keep) if t is not None and not t.done()]
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)

    async def _consume(self, key: str) -> None:
        """Read the user stream until the key expires (returns) or reconnects run out (raises)."""
        from vietquant.adapters._ws import RECONNECTED, stream_messages

        url = f"{self._ws_base}/private/ws/{key}"
        stream = stream_messages(
            url,
            decode=decode_decimal,
            on_connect=self._on_connect,
            max_reconnects=3,
            label=f"{self._label} user data stream",  # the URL path is the listenKey
        )
        try:
            async with contextlib.aclosing(stream) as messages:
                async for message in messages:
                    if message is RECONNECTED:
                        diag.count(__name__, "reconnects")
                        self._gap(
                            "user data stream reconnected; events in the gap are lost, "
                            "missed fills are fetched; reconcile open orders and positions"
                        )
                        continue
                    if self._handle(message):
                        return
        except AdapterError as exc:
            raise AdapterError(str(exc).replace(key, "<listenKey>")) from None

    async def _keepalive(self) -> None:
        """PUT the listenKey on a timer; returns when the key is gone so the stream is rebuilt."""
        failures = 0
        while True:
            await asyncio.sleep(self._keepalive_s)
            try:
                await asyncio.to_thread(self._listen_key, "PUT")
                failures = 0
            except AdapterError as exc:
                _, code, _ = parse_error(exc)
                diag.record_error(__name__, "keepalive", exc)
                failures += 1
                if code == -1125 or failures >= 2:  # -1125: "This listenKey does not exist."
                    return

    def _handle(self, message: Any) -> bool:
        """Decode one user-data message and queue its events; true when the listenKey expired."""
        try:
            events, expired = wire.decode_user_event(message, now_ns(), self._unmapped)
        except AdapterError as exc:
            diag.record_error(__name__, "decode_user", exc)
            self._put(log_event(self._label, "error", f"undecodable user event: {exc}"))
            return False
        self._put(*events)
        return expired

    async def events(self) -> AsyncIterator[Event]:
        """Order, fill, position, account and log events until ``close``."""
        while True:
            item = await self._queue.get()
            if item is _CLOSED:
                self._queue.put_nowait(_CLOSED)  # let other consumers finish too
                return
            if isinstance(item, _Failure):
                raise item.error
            yield item

    # -------------------------------------------------------------------------------- trading
    def _require_connected(self) -> None:
        if self._task is None:
            raise AdapterError("call connect() first")

    async def _get(self, path: str, params: Mapping[str, str] | None = None) -> Any:
        try:
            return await asyncio.to_thread(self._signed, "GET", path, params or {})
        except AdapterError as exc:
            raise self._explain(exc) from None

    async def _mark_price(self, symbol: str) -> Decimal:
        try:
            payload = await asyncio.to_thread(
                _http.get_json,
                f"{self._base}/fapi/v1/premiumIndex",
                params={"symbol": symbol},
                limiter=self._limiter,
            )
        except AdapterError as exc:  # a timeout here is not an unknown order outcome
            raise AdapterError(
                f"{self._label}: the mark price of {symbol} for the notional cap could not be "
                f"read ({exc}); the order was not sent"
            ) from None
        try:
            mark = Decimal(str(payload["markPrice"]))
            if not mark.is_finite() or mark <= 0:
                raise ValueError(f"mark price {mark}")
        except (KeyError, TypeError, ArithmeticError, ValueError) as exc:
            raise AdapterError(
                f"no usable market price for the notional cap of {symbol} ({exc!r}); "
                "the order was not sent"
            ) from None
        return mark

    async def _notional(self, order: OrderRequest, symbol: str) -> Decimal:
        """Upper estimate of ``quantity x execution price``, never below what can be paid.

        A buy limit is bounded by its price.  A sell limit is evaluated at
        ``max(limit, mark)`` (a marketable sell fills at the book, not at its low limit) and a
        market order at the mark price plus ``_MARKET_SLIPPAGE``.  Without a usable mark price
        (the public ``premiumIndex``) the order is refused with ``AdapterError``.
        """
        is_limit = order.order_type.lower() == "limit" and order.price is not None
        if is_limit and order.side is Side.BUY:
            assert order.price is not None
            return order.quantity * order.price
        mark = await self._mark_price(symbol)
        if is_limit:
            assert order.price is not None
            return order.quantity * max(order.price, mark)
        return order.quantity * mark * (1 + _MARKET_SLIPPAGE)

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

    async def submit(self, order: OrderRequest) -> None:
        self._require_connected()
        params = order_params(order)
        if self.max_order_notional is not None:
            notional = await self._notional(order, params["symbol"])
            if notional > self.max_order_notional:
                diag.count(__name__, "cap_rejects")
                self._put(
                    self._reject(
                        order,
                        f"max_order_notional: {notional:.2f} exceeds the cap "
                        f"{self.max_order_notional}",
                    )
                )
                return
        symbol = params["symbol"]
        if self._dead_man_ms and symbol not in self._armed:  # no order rests unprotected
            try:
                await self._countdown(symbol, self._dead_man_ms)
            except AdapterError as exc:
                raise AdapterError(
                    f"{self._label}: the dead man's switch of {symbol} could not be armed "
                    f"({exc}); the order was not sent"
                ) from None
        self._symbols[order.client_order_id] = symbol
        self._traded.add(symbol)
        started = time.perf_counter_ns()
        try:
            await asyncio.to_thread(self._signed, "POST", "/fapi/v1/order", params)
        except AdapterError as exc:
            _SUBMIT_ACK.observe(time.perf_counter_ns() - started)
            status, code, message = parse_error(exc)
            lost = isinstance(exc, (_http.TransportError, _http.InvalidResponse))
            if lost or code in (-1006, -1007):
                raise UnknownOutcome(
                    f"{self._label}: execution status UNKNOWN; check open_orders() and fills "
                    f"before retrying: {exc}"
                ) from None
            if status == 400 and code is not None and code not in _NOT_REJECTIONS:
                diag.count(__name__, "rejects")
                self._symbols.pop(order.client_order_id, None)
                answer = _ORDER_ANSWERS.get(code, "")
                self._put(self._reject(order, f"{code}: {message}", answer))
                return
            raise self._explain(exc) from None
        _SUBMIT_ACK.observe(time.perf_counter_ns() - started)
        diag.count(__name__, "orders_submitted")

    def restore_orders(self, orders: Sequence[RestoredOrder]) -> None:
        """Remember the symbol and venue order id of each order an earlier run left working:
        ``cancel`` addresses it without a lookup, missed-fill recovery and the dead man's switch
        cover its symbol, and a recovered trade of it is named by its client id."""
        for order in orders:
            venue, symbol = split_instrument(order.instrument)
            if venue != VENUE:
                raise ValueError(
                    f"restored order {order.client_order_id}: instrument {order.instrument!r} is "
                    f"not a {VENUE} instrument"
                )
            self._symbols[order.client_order_id] = normalize_symbol(symbol)
            if order.venue_order_id:
                self._order_ids[order.venue_order_id] = order.client_order_id

    async def _symbol_of(self, client_order_id: str) -> str:
        symbol = self._symbols.get(client_order_id)
        if symbol is not None:
            return symbol
        for item in await self._get("/fapi/v1/openOrders") or []:
            if str(item["clientOrderId"]) == client_order_id:
                return str(item["symbol"])
        raise AdapterError(f"cancel {client_order_id!r}: unknown order (not open on the venue)")

    async def order_status(self, order: OrderRequest) -> OrderEvent | None:
        """The venue's report of ``order`` (``GET /fapi/v1/order`` by ``origClientOrderId``), or
        ``None`` when the venue has no such order.  What the runtime asks after a submit whose
        outcome is unknown."""
        self._require_connected()
        symbol = self._symbols.get(order.client_order_id) or normalize_symbol(
            split_instrument(order.instrument)[1]
        )
        try:
            row = await self._get(
                "/fapi/v1/order", {"symbol": symbol, "origClientOrderId": order.client_order_id}
            )
        except AdapterError as exc:
            if parse_error(exc)[1] == _ORDER_NOT_FOUND:
                return None
            raise
        event = wire.decode_open_order(row or {}, now_ns())
        if event is None:
            raise AdapterError(f"{self._label}: order {order.client_order_id}: unknown status")
        return event

    async def _countdown(self, symbol: str, millis: int) -> None:
        """``POST /fapi/v1/countdownCancelAll``: cancel the open orders of ``symbol`` after
        ``millis`` ms unless called again; 0 stops the countdown."""
        try:
            await asyncio.to_thread(
                self._signed,
                "POST",
                "/fapi/v1/countdownCancelAll",
                {"symbol": symbol, "countdownTime": str(millis)},
            )
        except AdapterError as exc:
            raise self._explain(exc) from None
        if millis:
            self._armed.add(symbol)
        else:
            self._armed.discard(symbol)

    async def dead_man(self, seconds: float | None, instruments: Sequence[str] = ()) -> None:
        """Dead man's switch: Binance cancels the open orders of every traded symbol (and of
        ``instruments``) ``seconds`` from now unless this is called again; ``None`` stops it.
        Call it as a heartbeat (a third of ``seconds`` is a good interval).  A symbol first
        traded later is covered by its first ``submit``."""
        self._require_connected()
        if seconds is not None and seconds < _MIN_DEAD_MAN_S:
            raise ValueError(f"dead man countdown must be at least {_MIN_DEAD_MAN_S:g} seconds")
        millis = 0 if seconds is None else int(seconds * 1000)
        self._dead_man_ms = millis
        symbols = {normalize_symbol(split_instrument(i)[1]) for i in instruments}
        symbols |= self._traded | set(self._symbols.values())
        if not millis:
            symbols |= self._armed
        failures: list[str] = []
        for symbol in sorted(symbols):
            try:
                await self._countdown(symbol, millis)
            except AdapterError as exc:
                failures.append(f"{symbol}: {exc}")
        if failures:
            raise AdapterError(f"{self._label}: dead man switch not set: " + "; ".join(failures))

    async def cancel(self, client_order_id: str) -> None:
        self._require_connected()
        symbol = await self._symbol_of(client_order_id)
        try:
            await asyncio.to_thread(
                self._signed,
                "DELETE",
                "/fapi/v1/order",
                {"symbol": symbol, "origClientOrderId": client_order_id},
            )
        except AdapterError as exc:
            raise self._explain(exc) from None

    async def cancel_all(self, instrument: str | None = None) -> None:
        """Cancel every open order of ``instrument``, or of all symbols when ``None``.

        ``DELETE /fapi/v1/allOpenOrders`` requires a symbol, so without one the symbols come from
        ``openOrders`` (weight 40).
        """
        self._require_connected()
        if instrument is not None:
            venue, symbol = split_instrument(instrument)
            if venue != VENUE:
                raise ValueError(f"instrument {instrument!r}: this broker trades {VENUE}:*")
            symbols = [normalize_symbol(symbol)]
        else:
            rows = await self._get("/fapi/v1/openOrders") or []
            symbols = sorted({str(row["symbol"]) for row in rows})
        failures: list[str] = []
        for symbol in symbols:  # every symbol is attempted; the failures are raised together
            try:
                await asyncio.to_thread(
                    self._signed, "DELETE", "/fapi/v1/allOpenOrders", {"symbol": symbol}
                )
            except AdapterError as exc:
                failures.append(f"{symbol}: {self._explain(exc)}")
        if failures:
            raise AdapterError(
                f"cancel_all failed for {len(failures)} of {len(symbols)} symbol(s): "
                + "; ".join(failures)
            )

    async def open_orders(self, instrument: str | None = None) -> list[OrderEvent]:
        """Current open orders as ``OrderEvent`` snapshots (use after a reconnect)."""
        self._require_connected()
        params: dict[str, str] = {}
        if instrument is not None:
            venue, symbol = split_instrument(instrument)
            if venue != VENUE:
                raise ValueError(f"instrument {instrument!r}: this broker trades {VENUE}:*")
            params["symbol"] = normalize_symbol(symbol)
        ts = now_ns()
        rows = await self._get("/fapi/v1/openOrders", params) or []
        decoded = (wire.decode_open_order(row, ts) for row in rows)
        return [event for event in decoded if event is not None]

    async def reconcile_open_orders(self, local_ids: Sequence[str]) -> list[str]:
        """Differences between the open orders you track and the venue's, as readable lines.

        Empty means they agree.  Each difference is counted in ``diagnostics`` as a
        ``reconcile_mismatches``.
        """
        venue_ids = {event.client_order_id for event in await self.open_orders()}
        local = set(local_ids)
        problems = [
            f"{cid}: tracked locally, not open on the venue" for cid in sorted(local - venue_ids)
        ]
        problems += [f"{cid}: open on the venue, not tracked" for cid in sorted(venue_ids - local)]
        if problems:
            diag.count(__name__, "reconcile_mismatches", len(problems))
        return problems

    async def account(self) -> AccountEvent:
        """Wallet, margin equity, available balance and used margin (``GET /fapi/v3/account``)."""
        self._require_connected()
        payload = await self._get("/fapi/v3/account")
        return wire.decode_account(payload, now_ns(), self.quote_currency)

    async def positions(self) -> list[PositionEvent]:
        """Non-zero positions, signed (``GET /fapi/v3/positionRisk``).  The server time just
        before the first call after ``connect`` bounds missed-fill recovery: trades up to it are
        in that snapshot."""
        self._require_connected()
        if not self._seeded_ms:
            self._seeded_ms = self._timestamp()
        rows = await self._get("/fapi/v3/positionRisk") or []
        return wire.decode_position_risk(rows, now_ns())

    @staticmethod
    def selftest() -> list[str]:
        """Offline checks: the wire core, the mainnet gate and the order builder."""
        problems = [f"wire: {p}" for p in wire.selftest()]
        cap = Decimal(100)
        gates = (
            ("testnet", {}, None, True),
            ("mainnet", {}, cap, False),
            ("mainnet", {_ALLOW_MAINNET: "1"}, None, False),
            ("mainnet", {_ALLOW_MAINNET: "1"}, Decimal(0), False),
            ("mainnet", {_ALLOW_MAINNET: "1"}, cap, True),
            ("mainnet", {_ALLOW_MAINNET: "0"}, cap, False),
            ("paper", {}, None, False),
        )
        for network, env, limit, allowed in gates:
            try:
                check_network(network, env, limit)
                passed = True
            except AdapterError:
                passed = False
            if passed != allowed:
                problems.append(f"network gate {network} {env} {limit}: expected {allowed}")
        try:
            broker = BinanceUsdmBroker()
        except AdapterError as exc:
            return [*problems, f"default broker must be the testnet: {exc}"]
        if broker.network != "testnet" or "demo-fapi" not in broker._base:
            problems.append("default network is not the testnet host")
        request = OrderRequest(
            client_order_id="vq-selftest",
            instrument=instrument_id(VENUE, "BTCUSDT"),
            side=Side.BUY,
            quantity=Decimal("0.001"),
            order_type="limit",
            price=Decimal("10000"),
            time_in_force="gtc",
        )
        if order_params(request)["timeInForce"] != "GTC":
            problems.append("order builder")
        for host_network, url in (
            ("testnet", "https://fapi.binance.com"),
            ("testnet", "https://x.io"),
        ):
            try:
                check_hosts(host_network, url)
                problems.append(f"check_hosts({host_network}, {url}) should raise")
            except AdapterError:
                pass
        return problems


__all__ = [
    "NETWORKS",
    "BinanceUsdmBroker",
    "BinanceUsdmData",
    "MAINNET_HOSTS",
    "TESTNET_HOSTS",
    "check_hosts",
    "check_network",
]
