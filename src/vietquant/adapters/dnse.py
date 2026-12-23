"""DNSE LightSpeed OpenAPI: Vietnamese market data (``DnseData``) and trading (``DnseBroker``).

Sources (read 2026-11-20): developers.dnse.com.vn guides (Market Data WebSocket, Trading Data
WebSocket, Lệnh giao dịch, Sandbox, Rate Limits, Versioning), the OpenAPI spec
``dnse-tech/openapi-sdk/spec/dnse-openapi-2026-09-15.yaml`` and the official Python SDK
(``dnse-tech/openapi-sdk``) for the exact REST signature and WebSocket framing.

**Units.**  DNSE quotes *stock* prices in **thousands of VND** in every market-data message
(REST secdef/trades/quotes/OHLC, WebSocket tick/top_price/ohlc/security_definition) and in
**VND** in the trading API (order price, positions, order events).  Derivative prices are index
points everywhere.  This module normalises market data to VND for stocks (``24.35`` ->
``24350``), leaves derivatives and indices unchanged, and sends/receives trading prices as VND,
so every price emitted here is directly comparable with ``vietquant.markets.vn`` rules.

**Instruments.**  ``VENUE:SYMBOL`` with ``HOSE`` (marketId STO), ``HNX`` (STX), ``UPCOM`` (UPX)
and ``HNXDS`` (DVX, VN30 futures).  Derivative symbols are DNSE's contract codes
(``41I1G4000``); the OHLC channels take the *symbol type* (``VN30F1M``) instead, as the DNSE
docs state, so subscribe bars with ``HNXDS:VN30F1M``.  Bonds (HCX) are not supported.

**Authentication.**  REST: HMAC-SHA256 over ``(request-target)``, ``date`` and a nonce
(base64, URL-escaped) in the ``X-Signature`` header, plus ``x-api-key`` and ``version``.
WebSocket: ``HMAC-SHA256(secret, "{key}:{timestamp}:{nonce}")`` in an ``auth`` message after
the ``welcome`` message.  Orders additionally need a *trading token* (8 h, from an email- or
smart-OTP): set ``DNSE_TRADING_TOKEN`` or call :meth:`DnseBroker.create_trading_token`.

Credentials are read at call time from ``DNSE_API_KEY``, ``DNSE_API_SECRET``,
``DNSE_ACCOUNT_NO`` (broker), ``DNSE_TRADING_TOKEN`` and ``DNSE_LOAN_PACKAGE_ID`` (broker) and
are never logged, stored in events or put in error messages.

Nothing here was run against the real service (no key was available): ``verified`` is empty.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import time
import uuid
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta, timezone
from decimal import Decimal
from email.utils import format_datetime
from typing import Any
from urllib.parse import quote

from vietquant.adapters import _global as g
from vietquant.adapters import vn_flows as flows
from vietquant.adapters import vn_reference as ref
from vietquant.adapters._http import RateLimiter, request
from vietquant.adapters._ws import RECONNECTED, stream_messages
from vietquant.adapters.base import (
    AdapterError,
    MissingCredentials,
    OrderRequest,
    ProviderInfo,
    RestoredOrder,
    UnknownOutcome,
    credential,
)
from vietquant.core.domain import Side
from vietquant.data.provenance import sourced, sourced_bars
from vietquant.data.sessions import daily_close_ns
from vietquant.distribution import extra_install_command
from vietquant.runtime.events import (
    AccountEvent,
    BarEvent,
    BookLevel,
    BookSnapshot,
    Event,
    FillEvent,
    InstrumentStatus,
    LogEvent,
    OrderEvent,
    OrderState,
    PositionEvent,
    QuoteTick,
    StatusEvent,
    TradeTick,
    instrument_id,
    split_instrument,
)
from vietquant.tables import Table

KEY_ENV = "DNSE_API_KEY"
SECRET_ENV = "DNSE_API_SECRET"
ACCOUNT_ENV = "DNSE_ACCOUNT_NO"
TOKEN_ENV = "DNSE_TRADING_TOKEN"
LOAN_ENV = "DNSE_LOAN_PACKAGE_ID"
VERSION_ENV = "DNSE_API_VERSION"

API_VERSION = "2026-07-23"
REST_URL = "https://openapi.dnse.com.vn"
SANDBOX_REST_URL = "https://sb-openapi.dnse.com.vn"
WS_URL = "wss://ws-openapi.dnse.com.vn"
SANDBOX_WS_URL = "wss://ws-sb-openapi.dnse.com.vn"
TOKEN_LIFETIME = 8 * 3600  # seconds; docs: "trading token valid for 8 hours"
HEARTBEAT_SECONDS = 25.0  # docs: clients should ping every 25 s

_ICT = timezone(timedelta(hours=7))  # Vietnam has no DST
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)

#: marketId -> venue used in instrument ids
MARKET_VENUES = {"STO": "HOSE", "STX": "HNX", "UPX": "UPCOM", "DVX": "HNXDS"}
#: venue -> multiplier from the market-data price unit to VND (derivatives: index points)
PRICE_SCALE = {"HOSE": 1000, "HNX": 1000, "UPCOM": 1000, "HNXDS": 1, "INDEX": 1}
_MARKET_TYPES = {"HOSE": "STOCK", "HNX": "STOCK", "UPCOM": "STOCK", "HNXDS": "DERIVATIVE"}
_OHLC_TYPES = {"HOSE": "STOCK", "HNX": "STOCK", "UPCOM": "STOCK", "HNXDS": "DERIVATIVE"}

#: interval -> (REST resolution, WebSocket resolution, seconds)
_RESOLUTIONS = {
    "1m": ("1", "1", 60),
    "3m": ("3", "3", 180),
    "5m": ("5", "5", 300),
    "15m": ("15", "15", 900),
    "30m": ("30", "30", 1800),
    "1h": ("1h", "1H", 3600),
    "1d": ("1D", "1D", 86400),
    "1w": ("1W", "1W", 604800),
}
_WS_INTERVALS = {ws: (name, secs) for name, (_, ws, secs) in _RESOLUTIONS.items()}
_CHANNELS = ("trades", "quotes", "book", "bars", "status")
_CONTROL = frozenset(
    {"welcome", "auth_success", "subscribed", "unsubscribed", "ping", "pong",
     "connection_expired", "error"}
)  # fmt: skip
_IGNORED_TYPES = frozenset({"b", "mi", "emi", "ii", "f", "s"})  # forming bars, indices, sessions

#: order types the DNSE guide "Lệnh giao dịch" lists per exchange; HNXDS is not documented per
#: board: the API reference lists these NORMAL types, PLO/ATO-less HNX rules are not applied.
ORDER_TYPES = {
    "HOSE": frozenset({"ATO", "ATC", "LO", "MTL"}),
    "HNX": frozenset({"ATC", "LO", "MAK", "MOK", "MTL", "PLO"}),
    "UPCOM": frozenset({"LO"}),
    "HNXDS": frozenset({"LO", "MTL", "MOK", "MAK", "ATO", "ATC"}),
}
MARKET_ORDER = {"HOSE": "MTL", "HNX": "MTL", "HNXDS": "MTL"}  # generic "market" -> venue type

_INFO = ProviderInfo(
    name="dnse",
    title="DNSE LightSpeed OpenAPI market data (HOSE, HNX, UPCoM, VN30F)",
    markets=("vn.hose", "vn.hnx", "vn.upcom", "vn.vn30f"),
    data=True,
    streaming=True,
    trading=False,
    paper_trading=False,
    requires_key=True,
    free_tier=(
        "API key and secret issued when a DNSE brokerage customer registers for LightSpeed "
        "API; per-endpoint quotas (OHLC 50,000/h and 100,000/day, security definition 1,000/h); "
        "WebSocket 10 connections per user and 200 streams per connection"
    ),
    terms_url="https://www.dnse.com.vn/dieu-khoan-dich-vu",
    docs_url="https://developers.dnse.com.vn/docs/guide/market-data/connect/",
    env=(KEY_ENV, SECRET_ENV),
    extras=("live",),
    verified="",
    notes=(
        "no keyless endpoint exists: REST answers 401 'X-API-Key header required' (2026-11-20)",
        "stock prices are normalised from thousands of VND to VND; derivatives stay in points",
        "bar ts = bar close (DNSE stamps the bar start); streamed bars are ohlc_closed only",
        "security_definition is a beginning-of-day message: status is HALTED or TRADING (=not "
        "halted); the session phase is not part of it",
        "expected_price (ATO/ATC) is emitted as StatusEvent AUCTION with the values in detail",
        "derivative bars use the symbol type (HNXDS:VN30F1M), ticks the contract (HNXDS:41I1G4000)",
    ),
)


# --------------------------------------------------------------------------- signing


def _http_date(moment: datetime) -> str:
    """RFC 5322 date as DNSE expects (``Fri, 16 Jan 2026 07:11:30 +0000``), locale independent."""
    return format_datetime(moment.astimezone(UTC))


def sign(
    secret: str,
    method: str,
    path: str,
    date_value: str,
    nonce: str,
    *,
    date_header: str = "date",
) -> str:
    """URL-escaped base64 HMAC-SHA256 over the DNSE signature string.

    The string is ``(request-target): {method} {path}`` / ``{date_header}: {date}`` /
    ``nonce: {nonce}`` joined by newlines; ``path`` has no query string.
    """
    text = (
        f"(request-target): {method.lower()} {path}\n"
        f"{date_header.lower()}: {date_value}\n"
        f"nonce: {nonce}"
    )
    mac = hmac.new(secret.encode(), text.encode(), hashlib.sha256).digest()
    return quote(base64.b64encode(mac).decode(), safe="")


def auth_headers(
    api_key: str,
    api_secret: str,
    method: str,
    path: str,
    *,
    version: str = API_VERSION,
    date_header: str = "Date",
    now: datetime | None = None,
    nonce: str | None = None,
) -> dict[str, str]:
    """REST authentication headers: ``x-api-key``, ``version``, date and ``X-Signature``."""
    date_value = _http_date(now or datetime.now(UTC))
    nonce = nonce or uuid.uuid4().hex
    signature = sign(api_secret, method, path, date_value, nonce, date_header=date_header)
    header = (
        f'Signature keyId="{api_key}",algorithm="hmac-sha256",'
        f'headers="(request-target) {date_header.lower()}",signature="{signature}",'
        f'nonce="{nonce}"'
    )
    return {
        "x-api-key": api_key,
        "version": version,
        date_header: date_value,
        "X-Signature": header,
    }


def auth_message(
    api_key: str, api_secret: str, *, now: float | None = None, nonce: str | None = None
) -> dict[str, Any]:
    """The WebSocket ``auth`` message (signature = HMAC-SHA256 hex of ``key:timestamp:nonce``)."""
    stamp = time.time() if now is None else now
    timestamp = int(stamp)
    nonce = nonce or str(int(stamp * 1_000_000))
    mac = hmac.new(api_secret.encode(), f"{api_key}:{timestamp}:{nonce}".encode(), hashlib.sha256)
    return {
        "action": "auth",
        "api_key": api_key,
        "signature": mac.hexdigest(),
        "timestamp": timestamp,
        "nonce": nonce,
    }


# --------------------------------------------------------------------------- parsing


def _tidy(value: Decimal) -> Decimal:
    whole = value.to_integral_value()
    return whole if value == whole else value.normalize()


def _price(value: object, scale: int, field: str) -> Decimal:
    return _tidy(g.dec(value, field) * scale)


def _size(value: object, field: str) -> Decimal:
    return _tidy(g.dec(value, field))


def ts_ns(value: object, field: str = "time") -> int:
    """Nanoseconds since the epoch for a DNSE time value.

    Accepts the WebSocket ``{"Seconds", "Nanos"}`` object, REST ``"YYYY-MM-DD HH:mm:ss.SSS"``
    strings (GMT+7, with or without a ``(GMT+7)`` suffix), ISO 8601 strings and epoch numbers
    (seconds, or milliseconds above 1e12).
    """
    if isinstance(value, Mapping):
        seconds = value.get("Seconds", value.get("seconds"))
        if seconds is None:
            raise AdapterError(f"field {field!r} has no Seconds: {dict(value)!r}")
        return int(seconds) * 1_000_000_000 + int(value.get("Nanos", value.get("nanos", 0)) or 0)
    if isinstance(value, bool) or value is None:
        raise AdapterError(f"field {field!r} is not a timestamp: {value!r}")
    if isinstance(value, int | float | Decimal):
        number = Decimal(str(value))
        return int(number * (1_000_000 if number > Decimal("1e12") else 1_000_000_000))
    if isinstance(value, str):
        text = value.strip().removesuffix("(GMT+7)").strip()
        try:
            moment = datetime.fromisoformat(text)
        except ValueError:
            raise AdapterError(f"field {field!r} is not a timestamp: {value!r}") from None
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=_ICT)
        return (moment - _EPOCH) // timedelta(microseconds=1) * 1000
    raise AdapterError(f"field {field!r} is not a timestamp: {value!r}")


def _need(msg: Mapping[str, Any], key: str) -> Any:
    try:
        return msg[key]
    except KeyError:
        raise AdapterError(f"DNSE message lacks field {key!r}") from None


def _venue_of(msg: Mapping[str, Any]) -> str:
    market = _need(msg, "marketId")
    try:
        return MARKET_VENUES[market]
    except KeyError:
        raise AdapterError(f"unsupported DNSE marketId {market!r}") from None


def _log(level: str, text: str, ts_init: int, **data: str) -> LogEvent:
    return LogEvent(
        ts_event=ts_init, ts_init=ts_init, level=level, message=text, source="dnse", data=data
    )


def _trade(msg: Mapping[str, Any], ts_init: int) -> TradeTick:
    venue = _venue_of(msg)
    side = {"BUY": Side.BUY, "SELL": Side.SELL}.get(str(msg.get("side", "")))
    return TradeTick(
        ts_event=ts_ns(_need(msg, "time")),
        ts_init=ts_init,
        instrument=instrument_id(venue, str(_need(msg, "symbol"))),
        price=_price(_need(msg, "matchPrice"), PRICE_SCALE[venue], "matchPrice"),
        size=_size(_need(msg, "matchQtty"), "matchQtty"),
        aggressor=side,
    )


def _levels(raw: object, scale: int, reverse: bool) -> tuple[BookLevel, ...]:
    levels = []
    for item in raw or ():
        price = _price(_need(item, "price"), scale, "price")
        size = _size(_need(item, "quantity"), "quantity")
        if price > 0 and size > 0:  # placeholder/empty levels carry no liquidity
            levels.append(BookLevel(price=price, size=size))
    return tuple(sorted(levels, key=lambda level: level.price, reverse=reverse))


def _quote(msg: Mapping[str, Any], ts_init: int, wanted: frozenset[str]) -> list[Event]:
    venue = _venue_of(msg)
    instrument = instrument_id(venue, str(_need(msg, "symbol")))
    ts_event = ts_ns(_need(msg, "time"))
    bids = _levels(msg.get("bid"), PRICE_SCALE[venue], True)
    asks = _levels(msg.get("offer"), PRICE_SCALE[venue], False)
    out: list[Event] = []
    if "quotes" in wanted:
        out.append(
            QuoteTick(
                ts_event=ts_event,
                ts_init=ts_init,
                instrument=instrument,
                bid=bids[0].price if bids else None,
                bid_size=bids[0].size if bids else Decimal(0),
                ask=asks[0].price if asks else None,
                ask_size=asks[0].size if asks else Decimal(0),
            )
        )
    if "book" in wanted:
        out.append(
            BookSnapshot(
                ts_event=ts_event, ts_init=ts_init, instrument=instrument, bids=bids, asks=asks
            )
        )
    return out


def _secdef(msg: Mapping[str, Any], ts_init: int) -> StatusEvent:
    venue = _venue_of(msg)
    scale = PRICE_SCALE[venue]
    sanction = str(msg.get("symbolTradingSanctionStatusCode") or "")
    halted = msg.get("securityStatus") == "HALT" or sanction in ("SUS", "TFR")
    detail = (
        f"security_definition board={msg.get('boardId', '')} "
        f"security={msg.get('securityStatus', '')} admin={msg.get('symbolAdminStatusCode', '')} "
        f"method={msg.get('symbolTradingMethodStatusCode', '')} sanction={sanction}"
    )
    return StatusEvent(
        ts_event=ts_ns(_need(msg, "time")),
        ts_init=ts_init,
        instrument=instrument_id(venue, str(_need(msg, "symbol"))),
        status=InstrumentStatus.HALTED if halted else InstrumentStatus.TRADING,
        reference=_price(_need(msg, "basicPrice"), scale, "basicPrice"),
        floor=_price(_need(msg, "floorPrice"), scale, "floorPrice"),
        ceiling=_price(_need(msg, "ceilingPrice"), scale, "ceilingPrice"),
        detail=detail,
    )


def _expected(msg: Mapping[str, Any], ts_init: int) -> StatusEvent:
    venue = _venue_of(msg)
    scale = PRICE_SCALE[venue]
    price = _price(_need(msg, "expectedTradePrice"), scale, "expectedTradePrice")
    qty = _size(_need(msg, "expectedTradeQuantity"), "expectedTradeQuantity")
    close = _price(msg.get("closePrice") or 0, scale, "closePrice")
    return StatusEvent(
        ts_event=ts_ns(_need(msg, "time")),
        ts_init=ts_init,
        instrument=instrument_id(venue, str(_need(msg, "symbol"))),
        status=InstrumentStatus.AUCTION,
        detail=f"expected_price={price} expected_quantity={qty} close_price={close}",
    )


def _bar(msg: Mapping[str, Any], venues: Mapping[str, str], ts_init: int) -> Event:
    symbol = str(_need(msg, "symbol"))
    kind = str(_need(msg, "type"))
    resolution = str(_need(msg, "resolution"))
    if resolution not in _WS_INTERVALS:
        raise AdapterError(f"unsupported DNSE bar resolution {resolution!r}")
    interval, seconds = _WS_INTERVALS[resolution]
    venue = "INDEX" if kind == "INDEX" else venues.get(symbol)
    if venue is None:
        return _log("warning", f"bar for unsubscribed symbol {symbol} dropped", ts_init)
    scale = PRICE_SCALE[venue]
    return BarEvent(
        ts_event=_bar_close(ts_ns(_need(msg, "time"), "time"), seconds),
        ts_init=ts_init,
        instrument=instrument_id(venue, symbol),
        interval=interval,
        open=_price(_need(msg, "open"), scale, "open"),
        high=_price(_need(msg, "high"), scale, "high"),
        low=_price(_need(msg, "low"), scale, "low"),
        close=_price(_need(msg, "close"), scale, "close"),
        volume=_size(_need(msg, "volume"), "volume"),
    )


def data_events(
    msg: Mapping[str, Any],
    *,
    venues: Mapping[str, str] | None = None,
    wanted: frozenset[str] = frozenset(_CHANNELS),
    ts_init: int,
) -> list[Event]:
    """Normalise one DNSE market-data message (``T`` = t/te/q/bc/sd/e) to events.

    ``venues`` maps a subscribed bar symbol to its venue (bar messages carry no market id).
    Forming bars (``b``), indices, foreign-investor and session messages produce nothing.
    Unknown message types produce a warning ``LogEvent`` instead of being dropped silently.
    """
    kind = msg.get("T")
    try:
        if kind in ("t", "te"):
            return [_trade(msg, ts_init)] if "trades" in wanted else []
        if kind == "q":
            return _quote(msg, ts_init, wanted)
        if kind == "bc":
            return [_bar(msg, venues or {}, ts_init)] if "bars" in wanted else []
        if kind == "sd":
            return [_secdef(msg, ts_init)] if "status" in wanted else []
        if kind == "e":
            return [_expected(msg, ts_init)] if "status" in wanted else []
    except AdapterError as exc:
        if "unsupported DNSE marketId" not in str(exc):
            raise
        return [_log("warning", str(exc), ts_init)]
    if kind in _IGNORED_TYPES:
        return []
    return [_log("warning", f"unrecognised DNSE message type T={kind!r}", ts_init)]


def decode_message(raw: str | bytes, encoding: str) -> Any:
    """Decode one WebSocket frame (``json`` text or ``msgpack`` binary)."""
    if encoding == "json":
        return g.loads(raw)
    if encoding == "msgpack":
        try:
            import msgpack
        except ImportError:
            raise AdapterError(
                f"msgpack encoding needs the live extra: {extra_install_command('live')}"
            ) from None
        try:
            return msgpack.unpackb(raw if isinstance(raw, bytes) else raw.encode(), raw=False)
        except Exception as exc:  # msgpack raises several unrelated types
            raise AdapterError(f"invalid msgpack payload: {exc}") from None
    raise ValueError(f"encoding must be 'json' or 'msgpack', got {encoding!r}")


def encode_message(message: Mapping[str, Any], encoding: str) -> str | bytes:
    if encoding == "json":
        return json.dumps(message)
    if encoding == "msgpack":
        try:
            import msgpack
        except ImportError:
            raise AdapterError(
                f"msgpack encoding needs the live extra: {extra_install_command('live')}"
            ) from None
        return msgpack.packb(message)
    raise ValueError(f"encoding must be 'json' or 'msgpack', got {encoding!r}")


# --------------------------------------------------------------------------- transport


def _credentials() -> tuple[str, str]:
    key, secret = credential(KEY_ENV), credential(SECRET_ENV)
    assert key is not None and secret is not None
    return key, secret


class _Rest:
    """Signed REST calls against one DNSE environment."""

    def __init__(self, base_url: str, version: str, date_header: str) -> None:
        self._base = base_url.rstrip("/")
        self._version = version
        self._date_header = date_header
        self._limiter = RateLimiter(5.0)

    def call(
        self,
        method: str,
        path: str,
        *,
        query: Mapping[str, Any] | None = None,
        body: Any = None,
        headers: Mapping[str, str] | None = None,
    ) -> Any:
        key, secret = _credentials()
        signed = auth_headers(
            key, secret, method, path, version=self._version, date_header=self._date_header
        )
        raw = request(
            method,
            f"{self._base}{path}",
            params=query,
            headers={**signed, **(headers or {})},
            body=body,
            limiter=self._limiter,
        )
        return g.loads(raw) if raw else None


def _version() -> str:
    return credential(VERSION_ENV, required=False) or API_VERSION


async def _heartbeat(ws: Any, encoding: str) -> None:
    try:
        while True:
            await asyncio.sleep(HEARTBEAT_SECONDS)
            await ws.send(encode_message({"action": "ping"}, encoding))
    except asyncio.CancelledError:
        raise
    except Exception:  # socket closed: the reader reconnects, a new heartbeat starts
        return


async def messages(
    url: str,
    subscribe: Sequence[Mapping[str, Any]],
    *,
    encoding: str,
    max_reconnects: int | None,
) -> AsyncIterator[Any]:
    """Authenticated DNSE stream: yield data messages (``dict``) and ``RECONNECTED``.

    Handles the welcome/auth handshake (fresh timestamp and nonce on every reconnect), answers
    the server's application-level ``ping`` with ``pong`` and sends its own every 25 s.  An
    ``error`` control message raises ``AdapterError``; ``connection_expired`` (8 h limit) is
    followed by the server closing the socket and the reconnect that ``RECONNECTED`` reports.
    """
    state: dict[str, Any] = {"ws": None, "beat": None}

    def decode(raw: str | bytes) -> Any:
        return decode_message(raw, encoding)

    def encode(message: Any) -> str | bytes:
        return encode_message(message, encoding)

    async def on_connect(ws: Any) -> None:
        if state["beat"] is not None:
            state["beat"].cancel()
        state["ws"] = ws
        welcome = decode(await asyncio.wait_for(ws.recv(), timeout=30))
        if welcome.get("action") != "welcome":
            raise AdapterError(f"DNSE stream did not send welcome: {welcome.get('action')!r}")
        key, secret = _credentials()
        await ws.send(encode(auth_message(key, secret)))
        reply = decode(await asyncio.wait_for(ws.recv(), timeout=30))
        if reply.get("action") != "auth_success":
            raise AdapterError(
                f"DNSE stream authentication failed: {reply.get('code')} {reply.get('message')}"
            )
        state["beat"] = asyncio.get_running_loop().create_task(_heartbeat(ws, encoding))

    try:
        async for message in stream_messages(
            f"{url}/v1/stream?encoding={encoding}",
            list(subscribe),
            decode=decode,
            encode=encode,
            on_connect=on_connect,
            ping_interval=None,  # DNSE keepalive is application level, not WebSocket frames
            max_reconnects=max_reconnects,
        ):
            if message is RECONNECTED:
                yield message
                continue
            action = message.get("action") if isinstance(message, Mapping) else None
            if action in _CONTROL:
                if action == "ping":
                    pong: dict[str, Any] = {"action": "pong"}
                    if message.get("timestamp") is not None:
                        pong["timestamp"] = message["timestamp"]
                    await state["ws"].send(encode(pong))
                elif action == "error":
                    raise AdapterError(
                        f"DNSE stream error {message.get('code')}: {message.get('message')}"
                    )
                continue
            yield message
    finally:
        if state["beat"] is not None:
            state["beat"].cancel()


# --------------------------------------------------------------------------- data provider


def _split(symbol: str) -> tuple[str, str]:
    try:
        venue, ticker = split_instrument(symbol)
    except ValueError:
        raise ValueError(
            f"symbol must look like 'HOSE:HPG' (venues {sorted(PRICE_SCALE)}), got {symbol!r}"
        ) from None
    if venue not in PRICE_SCALE:
        raise ValueError(f"unknown DNSE venue {venue!r}; use one of {sorted(PRICE_SCALE)}")
    return venue, ticker.upper()


def build_subscriptions(
    symbols: Sequence[str],
    channels: Sequence[str],
    *,
    boards: Sequence[str],
    bar_intervals: Sequence[str],
    trade_extra: bool,
    encoding: str,
) -> tuple[dict[str, Any], dict[str, str], frozenset[str]]:
    """``(subscribe message, {symbol: venue}, channels)`` for ``DnseData.stream``."""
    if not symbols:
        raise ValueError("symbols must not be empty")
    unknown = [c for c in channels if c not in _CHANNELS]
    if unknown or not channels:
        raise AdapterError(f"DNSE streams channels {list(_CHANNELS)}; unsupported: {unknown}")
    venues: dict[str, str] = {}
    for item in symbols:
        venue, ticker = _split(item)
        venues[ticker] = venue
    tickers = list(venues)
    wanted = frozenset(channels)
    names: list[str] = []
    for board in boards:
        if "trades" in wanted:
            names.append(f"{'tick_extra' if trade_extra else 'tick'}.{board}.{encoding}")
        if wanted & {"quotes", "book"}:
            names.append(f"top_price.{board}.{encoding}")
        if "status" in wanted:
            names += [
                f"security_definition.{board}.{encoding}",
                f"expected_price.{board}.{encoding}",
            ]
    if "bars" in wanted:
        for interval in bar_intervals:
            names.append(f"ohlc_closed.{_RESOLUTIONS[interval][1]}.{encoding}")
    message = {
        "action": "subscribe",
        "channels": [{"name": name, "symbols": tickers} for name in names],
    }
    return message, venues, wanted


class DnseData:
    """DNSE market data: ``bars`` over signed REST and ``stream`` over the WebSocket gateway.

    ``encoding`` is ``"json"`` or ``"msgpack"``; ``boards`` the boards to subscribe (``G1`` =
    round lots); ``bar_intervals`` the ``ohlc_closed`` resolutions; ``trade_extra`` selects the
    ``tick_extra`` channel (with the aggressor side) over plain ``tick``.
    """

    info = _INFO

    def __init__(
        self,
        *,
        encoding: str = "json",
        boards: Sequence[str] = ("G1",),
        bar_intervals: Sequence[str] = ("1m",),
        trade_extra: bool = True,
        date_header: str = "Date",
        max_reconnects: int | None = None,
    ) -> None:
        if encoding not in ("json", "msgpack"):
            raise ValueError(f"encoding must be 'json' or 'msgpack', got {encoding!r}")
        bad = [i for i in bar_intervals if i not in _RESOLUTIONS]
        if bad:
            raise ValueError(f"bar_intervals must be among {sorted(_RESOLUTIONS)}, got {bad}")
        if not boards:
            raise ValueError("boards must not be empty")
        self.encoding = encoding
        self.boards = tuple(boards)
        self.bar_intervals = tuple(bar_intervals)
        self.trade_extra = trade_extra
        self._max_reconnects = max_reconnects
        self._rest = _Rest(REST_URL, _version(), date_header)

    def bars(self, symbol: str, interval: str, start: datetime, end: datetime) -> Table:
        """Historical bars from ``GET /price/ohlc`` (close-stamped, prices in VND for stocks).

        ``symbol`` is an instrument id (``HOSE:HPG``, ``HNXDS:VN30F1M``, ``INDEX:VNINDEX``).
        Supported intervals: 1m, 3m, 5m, 15m, 30m, 1h, 1d, 1w.  The bar time ``t`` is taken as
        the bar open (as in the WebSocket ``ohlc`` docs), so ``ts = t + interval``; a daily bar
        is stamped at 15:00 Vietnam time (08:00 UTC) of the trading date of ``t``, the Vietnamese
        daily close of :mod:`vietquant.data.sessions` (WebSocket daily bars too).
        """
        start, end = g.check_window(start, end)
        if interval not in _RESOLUTIONS:
            raise ValueError(f"interval must be one of {sorted(_RESOLUTIONS)}, got {interval!r}")
        resolution, _, seconds = _RESOLUTIONS[interval]
        venue, ticker = _split(symbol)
        scale = PRICE_SCALE[venue]
        kind = "INDEX" if venue == "INDEX" else _OHLC_TYPES[venue]
        cursor = int(start.timestamp()) - seconds
        rows: list[tuple[Any, ...]] = []
        for _ in range(1000):
            page = self._rest.call(
                "GET",
                "/price/ohlc",
                query={
                    "symbol": ticker,
                    "type": kind,
                    "resolution": resolution,
                    "from": cursor,
                    "to": int(end.timestamp()),
                },
            )
            rows.extend(_rest_bars(page, scale, seconds))
            following = int(page.get("nextTime") or 0)
            if following <= cursor:
                break
            cursor = following
        fetched = datetime.now(UTC)
        return sourced_bars(
            g.bars_table(symbol, rows, start, end),
            seconds,
            source="dnse",
            endpoint="/price/ohlc",
            params={
                "symbol": symbol,
                "interval": interval,
                "from": start.isoformat(),
                "to": end.isoformat(),
            },
            fetched_at=fetched,
        )

    def security_definition(self, symbol: str, board: str = "G1") -> list[StatusEvent]:
        """Today's price band and halt state (``GET /price/{symbol}/secdef``) as ``StatusEvent``."""
        _, ticker = _split(symbol)
        raw = self._rest.call(
            "GET", f"/price/{quote(ticker, safe='')}/secdef", query={"boardId": board}
        )
        items = raw if isinstance(raw, list) else [raw]
        now = g.now_ns()
        return [_secdef(item, now) for item in items]

    async def stream(self, symbols: Sequence[str], channels: Sequence[str]) -> AsyncIterator[Event]:
        """Live events; ``channels`` among trades, quotes, book, bars, status."""
        message, venues, wanted = build_subscriptions(
            symbols,
            channels,
            boards=self.boards,
            bar_intervals=self.bar_intervals,
            trade_extra=self.trade_extra,
            encoding=self.encoding,
        )
        async for item in messages(
            WS_URL, [message], encoding=self.encoding, max_reconnects=self._max_reconnects
        ):
            now = g.now_ns()
            if item is RECONNECTED:
                yield _log("warning", "dnse stream reconnected; ticks in the gap are lost", now)
                continue
            for event in data_events(item, venues=venues, wanted=wanted, ts_init=now):
                yield event

    async def close(self) -> None:
        return None


def _bar_close(opened_ns: int, seconds: int) -> int:
    """Close stamp of a bar opened at ``opened_ns``: open + interval, except that a daily bar
    closes at 15:00 Vietnam time of its trading date (not at 09:00 or midnight the next day)."""
    if seconds == 86400:
        day = g.ns_to_datetime(opened_ns).astimezone(_ICT).date()
        return daily_close_ns(day, "vn")
    return opened_ns + seconds * 1_000_000_000


def _rest_bars(page: Mapping[str, Any], scale: int, seconds: int) -> list[tuple[Any, ...]]:
    arrays = [page.get(key) for key in ("t", "o", "h", "l", "c", "v")]
    if any(a is None for a in arrays) and not any(arrays):
        return []
    if any(not isinstance(a, list) for a in arrays) or len({len(a) for a in arrays}) != 1:
        raise AdapterError("DNSE OHLC payload arrays t/o/h/l/c/v are missing or differ in length")
    rows = []
    for t, o, h, low, c, v in zip(*arrays, strict=True):
        close = g.ns_to_datetime(_bar_close(int(t) * 1_000_000_000, seconds))
        rows.append(
            (
                close,
                _price(o, scale, "o"),
                _price(h, scale, "h"),
                _price(low, scale, "l"),
                _price(c, scale, "c"),
                _size(v, "v"),
            )
        )
    return rows


# --------------------------------------------------------------------------- reference and flows

_MARKET_IDS = {"HOSE": "STO", "HNX": "STX", "UPCOM": "UPX"}
_GROUPS = {"stock": "ST", "etf": "EF", "cw": "EW", "future": "FU", "bond": "BS"}
_GROUP_KINDS = {v: k for k, v in _GROUPS.items()}
_PUT_THROUGH_BOARDS = ("T1", "T3", "T4", "T6")  # secdef docs: in-session / post-close, lot / odd
_DNSE_SOURCE = "dnse"
_VN_INFO = ProviderInfo(
    name="dnse-vn",
    title="DNSE OpenAPI reference and flow data (listings, members, status, flows, trades)",
    markets=("vn.hose", "vn.hnx", "vn.upcom", "vn.vn30f"),
    data=True,
    streaming=False,
    trading=False,
    paper_trading=False,
    requires_key=True,
    free_tier="same API key and rate limits as `dnse`; no extra fee documented",
    terms_url=_INFO.terms_url,
    docs_url=_INFO.docs_url,
    env=(KEY_ENV, SECRET_ENV),
    extras=(),
    verified="",
    notes=(
        "reference and flow tables (not bars): listing, index_members, price_limits, status, "
        "trading_days, foreign_flow, foreign_room, block_trades, volume_profile; industries, "
        "corporate_events and proprietary_flow are not documented by DNSE",
        "built from the official OpenAPI spec only and run against synthetic payloads, never live",
        "index membership and listings are current-state only; snapshot them",
    ),
)


def _text(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _bare(symbol: str) -> tuple[str | None, str]:
    """``(venue or None, ticker)`` of ``HPG`` or ``HOSE:HPG``."""
    if ":" in symbol:
        venue, ticker = _split(symbol)
        return venue, ticker
    ticker = symbol.strip().upper()
    if not ticker or not ticker.isalnum():
        raise ValueError(f"symbol must be letters and digits (optionally VENUE:SYMBOL): {symbol!r}")
    return None, ticker


class DnseVnData:
    """DNSE OpenAPI market data as :class:`~vietquant.adapters.vn_reference.VnReference` and
    :class:`~vietquant.adapters.vn_flows.VnFlows` (signed REST; needs ``DNSE_API_KEY`` and
    ``DNSE_API_SECRET``).

    ``publication_lag`` is added to the close of a trading day for ``available_at`` of daily
    rows (not documented [unverified]).  ``page_limit`` is the ``limit`` sent to paged endpoints
    (the maximum is not documented [unverified]).  ``block_boards`` are the put-through boards
    scanned by :meth:`block_trades`.

    Not documented by DNSE, so ``NotAvailable``: sector (ICB) codes, market-level corporate
    events (``corporate-action-history`` is per account), proprietary flow, bonds, the price
    band of a past day, index weights (``weight`` is ``None``).  ``index_members`` and
    ``listing`` serve the current state only.
    """

    info = _VN_INFO

    def __init__(
        self,
        data: DnseData | None = None,
        *,
        publication_lag: timedelta = timedelta(0),
        page_limit: int = 1000,
        block_boards: Sequence[str] = _PUT_THROUGH_BOARDS,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        if page_limit <= 0:
            raise ValueError("page_limit must be positive")
        if not block_boards:
            raise ValueError("block_boards must not be empty")
        self._rest = (data or DnseData())._rest
        self._lag = publication_lag
        self._limit = page_limit
        self._blocks = tuple(block_boards)
        self._clock = clock

    # ----------------------------------------------------------------- transport

    def _cite(self, table: Any, path: str, params: Mapping[str, Any], fetched: datetime) -> Any:
        return sourced(table, source=_DNSE_SOURCE, endpoint=path, params=params, fetched_at=fetched)

    def _closed(self, day: date) -> datetime:
        return ref.at(day, ref.CLOSE_TIME) + self._lag

    def _instruments(self, query: Mapping[str, Any]) -> list[Mapping[str, Any]]:
        """All rows of ``GET /market/instruments`` (paged by ``page``/``limit``)."""
        rows: list[Mapping[str, Any]] = []
        for page in range(1, 10_000):
            reply = self._rest.call(
                "GET",
                "/market/instruments",
                query={**query, "limit": self._limit, "page": page},
            )
            data = reply.get("data") if isinstance(reply, dict) else None
            if not data:
                break
            if not isinstance(data, list):
                raise AdapterError("DNSE instruments response has an unexpected shape")
            rows.extend(data)
            total = reply.get("total")
            if len(data) < self._limit or (isinstance(total, int) and len(rows) >= total):
                break
        return rows

    def _secdef_rows(self, symbols: Sequence[str]) -> tuple[list[Mapping[str, Any]], datetime]:
        if not symbols:
            raise ValueError("pass at least one symbol: DNSE serves the price band per symbol")
        fetched = self._clock()
        out: list[Mapping[str, Any]] = []
        for symbol in symbols:
            _, ticker = _bare(symbol)
            raw = self._rest.call(
                "GET", f"/price/{quote(ticker, safe='')}/secdef", query={"boardId": "G1"}
            )
            out.extend(raw if isinstance(raw, list) else [raw])
        return out, fetched

    @staticmethod
    def _day_bounds(day: date) -> tuple[int, int]:
        first = datetime.combine(day, datetime.min.time(), tzinfo=_ICT)
        return int(first.timestamp()), int(first.timestamp()) + 86399

    @staticmethod
    def _weekdays(start: date, end: date) -> list[date]:
        ref.window(start, end)
        days = (start + timedelta(days=i) for i in range((end - start).days + 1))
        return [d for d in days if d.weekday() < 5]

    # ----------------------------------------------------------------- reference

    def listing(self, exchange: str, kind: str = "stock") -> Table:
        """``GET /market/instruments?marketId=&securityGroupId=``.  Exchange HOSE, HNX or UPCOM;
        ``kind="future"`` needs ``exchange="HNXDS"`` (marketId DVX); ``bond`` raises
        ``NotAvailable`` (HCX is not supported).  ``index_names`` is the comma-joined list of the
        indices the symbol belongs to."""
        wanted = ref.kind_of(kind)
        if wanted == "bond":
            raise ref.NotAvailable("DNSE bonds (HCX) are not supported by VietQuant")
        if wanted == "future":
            if exchange.strip().upper() != "HNXDS":
                raise ValueError("future listings live on exchange 'HNXDS'")
            board, market = "HNXDS", "DVX"
        else:
            board = ref.exchange_of(exchange)
            market = _MARKET_IDS[board]
        fetched = self._clock()
        query = {"marketId": market, "securityGroupId": _GROUPS[wanted]}
        out = []
        for item in self._instruments(query):
            group = _GROUP_KINDS.get(str(item.get("securityGroupId")))
            if str(item.get("marketId")) != market or group != wanted:
                raise AdapterError(
                    f"DNSE instrument {item.get('symbol')!r} does not match the request "
                    f"{market}/{_GROUPS[wanted]}"
                )
            out.append(
                {
                    "symbol": str(_need(item, "symbol")).upper(),
                    "exchange": board,
                    "kind": wanted,
                    "name": _text(item.get("name")) or _text(item.get("shortName")),
                    "listed_date": ref.optional_day(item.get("listedDate"), "listedDate"),
                    "index_names": ",".join(item.get("indexName") or []) or None,
                    "available_at": fetched,
                }
            )
        out.sort(key=lambda r: r["symbol"])
        table = ref.build("vn_listing", ref.LISTING_COLUMNS, out)
        return self._cite(table, "/market/instruments", query, fetched)

    def index_members(self, index: str, on: date | None = None) -> Table:
        """Current members of ``index`` (``VN30``, ``VN100``, ``HNX30`` are documented) from
        ``/market/instruments?indexName=``; ``weight`` is ``None``.  ``on`` other than today
        raises ``NotAvailable``."""
        if on is not None and on != ref.today():
            raise ref.NotAvailable(
                "DNSE serves the current index membership only; read a ReferenceStore snapshot"
            )
        name = index.strip().upper()
        if not name.isalnum():
            raise ValueError(f"index must be letters and digits, got {index!r}")
        fetched = self._clock()
        query = {"indexName": name}
        rows = self._instruments(query)
        if not rows:
            raise AdapterError(f"DNSE returned no members for index {name!r}; is the code right?")
        symbols = sorted({str(_need(item, "symbol")).upper() for item in rows})
        members = [
            {"index": name, "symbol": s, "weight": None, "available_at": fetched} for s in symbols
        ]
        table = ref.build("vn_index_members", ref.MEMBER_COLUMNS, members)
        ref.ensure(ref.check_index_members(table), f"DNSE members of {name}")
        return self._cite(table, "/market/instruments", query, fetched)

    def industries(self) -> Table:
        raise ref.NotAvailable(
            "DNSE OpenAPI exposes no sector (ICB) codes [unverified]; use SsiVnData.industries"
        )

    def corporate_events(self, start: date, end: date) -> Table:
        raise ref.NotAvailable(
            "DNSE documents corporate-action history per account only "
            "(/accounts/{accountNo}/corporate-action-history); use SsiVnData.corporate_events"
        )

    def price_limits(self, on: date | None = None, symbols: Sequence[str] | None = None) -> Table:
        """Today's ceiling, floor and reference of ``symbols`` (``GET /price/{symbol}/secdef``;
        required, the endpoint is per symbol).  A past ``on`` raises ``NotAvailable``.  Stock
        prices x1000 to VND.  ``available_at`` is the record time of the band."""
        if on is not None and on != ref.today():
            raise ref.NotAvailable("DNSE secdef gives today's price band only")
        items, fetched = self._secdef_rows(list(symbols or ()))
        out = []
        for item in items:
            venue = _venue_of(item)
            scale = PRICE_SCALE[venue]
            stamp = g.ns_to_datetime(ts_ns(_need(item, "time")))
            out.append(
                {
                    "symbol": str(_need(item, "symbol")).upper(),
                    "exchange": venue,
                    "date": stamp.astimezone(_ICT).date(),
                    "ceiling": _price(_need(item, "ceilingPrice"), scale, "ceilingPrice"),
                    "floor": _price(_need(item, "floorPrice"), scale, "floorPrice"),
                    "reference": _price(_need(item, "basicPrice"), scale, "basicPrice"),
                    "available_at": stamp,
                }
            )
        table = ref.build("vn_price_limits", ref.LIMIT_COLUMNS, out)
        ref.ensure(ref.check_price_limits(table), "DNSE price limits")
        params = {"symbols": list(symbols or ())}
        return self._cite(table, "/price/{symbol}/secdef", params, fetched)

    def status(self, symbols: Sequence[str]) -> Table:
        """Halt flag and administrative, method and sanction codes of ``symbols`` today
        (``GET /price/{symbol}/secdef``).  ``halted`` follows the adapter's stream mapping:
        ``securityStatus == HALT`` or sanction ``SUS``/``TFR``."""
        items, fetched = self._secdef_rows(list(symbols))
        out = []
        for item in items:
            venue = _venue_of(item)
            scale = PRICE_SCALE[venue]
            stamp = g.ns_to_datetime(ts_ns(_need(item, "time")))
            sanction = _text(item.get("symbolTradingSanctionStatusCode"))
            out.append(
                {
                    "symbol": str(_need(item, "symbol")).upper(),
                    "exchange": venue,
                    "board": _text(item.get("boardId")),
                    "halted": item.get("securityStatus") == "HALT" or sanction in ("SUS", "TFR"),
                    "admin_status": _text(item.get("symbolAdminStatusCode")),
                    "method_status": _text(item.get("symbolTradingMethodStatusCode")),
                    "sanction_status": sanction,
                    "ceiling": _price(_need(item, "ceilingPrice"), scale, "ceilingPrice"),
                    "floor": _price(_need(item, "floorPrice"), scale, "floorPrice"),
                    "reference": _price(_need(item, "basicPrice"), scale, "basicPrice"),
                    "listed_date": ref.optional_day(item.get("listingDate"), "listingDate"),
                    "final_trade_date": ref.optional_day(
                        item.get("finalTradeDate"), "finalTradeDate"
                    ),
                    "as_of": stamp,
                    "available_at": stamp,
                }
            )
        table = ref.build("vn_status", ref.STATUS_COLUMNS, out)
        ref.ensure(ref.check_price_limits(table), "DNSE status price band")
        return self._cite(table, "/price/{symbol}/secdef", {"symbols": list(symbols)}, fetched)

    def trading_days(self, start: date, end: date) -> Table:
        """Days of ``GET /market/working-dates`` inside ``[start, end]``.  The endpoint lists a
        window around today; a range it does not cover raises ``NotAvailable`` rather than
        answering a partial calendar.  Whether it takes range parameters is not documented
        [unverified]."""
        ref.window(start, end)
        fetched = self._clock()
        reply = self._rest.call("GET", "/market/working-dates")
        raw = reply.get("workingDates") if isinstance(reply, dict) else None
        if not isinstance(raw, list) or not raw:
            raise AdapterError("DNSE working-dates response has no workingDates")
        days = sorted({ref.day_of(v, "workingDates") for v in raw})
        if start < days[0] or end > days[-1]:
            raise ref.NotAvailable(
                f"DNSE working-dates covers {days[0]}..{days[-1]}, not {start}..{end}"
            )
        rows = [{"date": d, "available_at": fetched} for d in days if start <= d <= end]
        table = ref.build("vn_trading_days", ref.DAY_COLUMNS, rows)
        return self._cite(table, "/market/working-dates", {}, fetched)

    # ----------------------------------------------------------------- flows

    def _last_foreign_rows(
        self, symbol: str, start: date, end: date
    ) -> tuple[str, list[tuple[date, Mapping[str, Any]]], datetime]:
        """The last intraday row of each weekday from ``GET /price/{symbol}/foreign-trading``
        (the ``total*`` fields are cumulative for the day)."""
        _, ticker = _bare(symbol)
        fetched = self._clock()
        found = []
        for day in self._weekdays(start, end):
            first, last = self._day_bounds(day)
            reply = self._rest.call(
                "GET",
                f"/price/{quote(ticker, safe='')}/foreign-trading",
                query={"boardId": "G1", "from": first, "to": last, "limit": 1, "order": "DESC"},
            )
            rows = reply.get("foreigners") if isinstance(reply, dict) else None
            if not rows:
                continue
            latest = max(rows, key=lambda r: ts_ns(_need(r, "time")))
            stamp = g.ns_to_datetime(ts_ns(_need(latest, "time"))).astimezone(_ICT).date()
            if stamp != day:
                raise AdapterError(f"DNSE foreign-trading for {day} returned a row of {stamp}")
            found.append((day, latest))
        return ticker, found, fetched

    def foreign_flow(self, symbol: str, start: date, end: date) -> Table:
        """Daily foreign buy/sell from the last ``foreign-trading`` row of each day
        (``totalBuyVolume``, ``totalBuyTradedAmount`` ... cumulative for the day; the amounts are
        VND judging from the documentation sample [unverified]).  ``net`` = buy - sell.  One
        request per weekday.  Round-lot board G1 only."""
        ticker, found, fetched = self._last_foreign_rows(symbol, start, end)
        out = []
        for day, row in found:
            bv = _size(_need(row, "totalBuyVolume"), "totalBuyVolume")
            sv = _size(_need(row, "totalSellVolume"), "totalSellVolume")
            bx = _size(_need(row, "totalBuyTradedAmount"), "totalBuyTradedAmount")
            sx = _size(_need(row, "totalSellTradedAmount"), "totalSellTradedAmount")
            out.append(
                {
                    "symbol": ticker,
                    "date": day,
                    "buy_volume": bv,
                    "buy_value": bx,
                    "sell_volume": sv,
                    "sell_value": sx,
                    "net_volume": bv - sv,
                    "net_value": bx - sx,
                    "available_at": self._closed(day),
                }
            )
        table = ref.build("vn_foreign_flow", flows.FOREIGN_FLOW_COLUMNS, out)
        ref.ensure(flows.check_flow(table), f"DNSE foreign flow of {ticker}")
        params = {"symbol": ticker, "from": start.isoformat(), "to": end.isoformat()}
        return self._cite(table, "/price/{symbol}/foreign-trading", params, fetched)

    def foreign_room(self, symbol: str, start: date, end: date) -> Table:
        """Daily ``foreignerOrderLimitQuantity`` (room_total) and ``foreignerBuyPossibleQuantity``
        (room_remaining) at the last ``foreign-trading`` row of each day.  The documentation
        sample has remaining above total, so the meaning of both is [unverified] and only
        negative values are refused."""
        ticker, found, fetched = self._last_foreign_rows(symbol, start, end)
        out = [
            {
                "symbol": ticker,
                "date": day,
                "room_total": _size(
                    _need(row, "foreignerOrderLimitQuantity"), "foreignerOrderLimitQuantity"
                ),
                "room_remaining": _size(
                    _need(row, "foreignerBuyPossibleQuantity"), "foreignerBuyPossibleQuantity"
                ),
                "available_at": self._closed(day),
            }
            for day, row in found
        ]
        table = ref.build("vn_foreign_room", flows.FOREIGN_ROOM_COLUMNS, out)
        ref.ensure(flows.check_foreign_room(table), f"DNSE foreign room of {ticker}")
        params = {"symbol": ticker, "from": start.isoformat(), "to": end.isoformat()}
        return self._cite(table, "/price/{symbol}/foreign-trading", params, fetched)

    def proprietary_flow(self, index: str, start: date, end: date) -> Table:
        raise ref.NotAvailable(
            "DNSE OpenAPI documents no proprietary flow; use SsiVnData.proprietary_flow"
        )

    def _trades(self, ticker: str, board: str, day: date) -> list[Mapping[str, Any]]:
        """Every row of ``GET /price/{symbol}/trades`` for one board and day, following
        ``nextPageToken`` (sent back as the ``nextPageToken`` query parameter [unverified])."""
        first, last = self._day_bounds(day)
        rows: list[Mapping[str, Any]] = []
        token: str | None = None
        for _ in range(100_000):
            query: dict[str, Any] = {
                "boardId": board,
                "from": first,
                "to": last,
                "limit": self._limit,
            }
            if token:
                query["nextPageToken"] = token
            reply = self._rest.call("GET", f"/price/{quote(ticker, safe='')}/trades", query=query)
            page = reply.get("trades") if isinstance(reply, dict) else None
            rows.extend(page or [])
            token = _text(reply.get("nextPageToken")) if isinstance(reply, dict) else None
            if not token or not page:
                break
        return rows

    def block_trades(self, symbol: str, start: date, end: date) -> Table:
        """Put-through trades from ``/price/{symbol}/trades`` on boards ``block_boards``
        (T1/T3 round lot, T4/T6 odd lot): one row per trade (``granularity="trade"``), prices
        x1000 to VND for stocks.  One or more requests per weekday and board."""
        venue, ticker = _bare(symbol)
        scale = PRICE_SCALE.get(venue or "HOSE", 1)
        fetched = self._clock()
        out = []
        for day in self._weekdays(start, end):
            for board in self._blocks:
                for row in self._trades(ticker, board, day):
                    price = _price(_need(row, "matchPrice"), scale, "matchPrice")
                    quantity = _size(_need(row, "matchQtty"), "matchQtty")
                    stamp = g.ns_to_datetime(ts_ns(_need(row, "time")))
                    out.append(
                        {
                            "symbol": ticker,
                            "date": day,
                            "ts": stamp,
                            "board": str(row.get("boardId") or board),
                            "price": price,
                            "quantity": quantity,
                            "value": price * quantity,
                            "granularity": "trade",
                            "available_at": stamp + self._lag,
                        }
                    )
        out.sort(key=lambda r: (r["ts"], r["board"]))
        table = ref.build("vn_block_trades", flows.BLOCK_COLUMNS, out)
        ref.ensure(flows.check_block_trades(table), f"DNSE put-through trades of {ticker}")
        params = {
            "symbol": ticker,
            "boards": list(self._blocks),
            "from": start.isoformat(),
            "to": end.isoformat(),
        }
        return self._cite(table, "/price/{symbol}/trades", params, fetched)

    def volume_profile(self, symbol: str, on: date, board: str = "G1") -> Table:
        """Traded volume per price on ``on`` for ``board`` (G1 round lot by default), aggregated
        from ``/price/{symbol}/trades``: ``buy_volume``/``sell_volume`` by the reported
        aggressor side, ``other_volume`` for unspecified.  The profile adds up to the sum of
        the trades' ``matchQtty``."""
        venue, ticker = _bare(symbol)
        scale = PRICE_SCALE.get(venue or "HOSE", 1)
        fetched = self._clock()
        bins: dict[Decimal, list[Decimal]] = {}
        counts: dict[Decimal, int] = {}
        for row in self._trades(ticker, board, on):
            price = _price(_need(row, "matchPrice"), scale, "matchPrice")
            quantity = _size(_need(row, "matchQtty"), "matchQtty")
            slot = bins.setdefault(price, [Decimal(0), Decimal(0), Decimal(0)])
            side = str(row.get("side") or "").upper()
            slot[0 if side == "BUY" else 1 if side == "SELL" else 2] += quantity
            counts[price] = counts.get(price, 0) + 1
        stamp = self._closed(on)
        out = [
            {
                "symbol": ticker,
                "date": on,
                "board": board,
                "price": price,
                "volume": sum(bins[price]),
                "buy_volume": bins[price][0],
                "sell_volume": bins[price][1],
                "other_volume": bins[price][2],
                "trades": counts[price],
                "available_at": stamp,
            }
            for price in sorted(bins)
        ]
        table = ref.build("vn_volume_profile", flows.PROFILE_COLUMNS, out)
        ref.ensure(flows.check_profile(table), f"DNSE volume profile of {ticker}")
        params = {"symbol": ticker, "date": on.isoformat(), "board": board}
        return self._cite(table, "/price/{symbol}/trades", params, fetched)


# --------------------------------------------------------------------------- trading


def build_order(
    order: OrderRequest,
    *,
    loan_package_id: int,
    market_type: str = "STOCK",
    market_orders: Mapping[str, str] = MARKET_ORDER,
) -> tuple[str, dict[str, Any]]:
    """``(venue, POST body)`` for a NORMAL order; ``ValueError`` names the offending field.

    Prices are VND for stocks and index points for derivatives; stock prices must be whole VND
    (a price like ``24.35`` is a thousands-of-VND value and is refused).  ``price`` is ``0`` for
    every type except ``LO``/``PLO``, as the DNSE guide requires.  DNSE orders have no time in
    force: only ``"day"`` is accepted.
    """
    venue, ticker = split_instrument(order.instrument)
    if venue not in ORDER_TYPES:
        raise ValueError(f"instrument venue {venue!r} is not a DNSE venue {sorted(ORDER_TYPES)}")
    if _MARKET_TYPES[venue] != market_type:
        raise ValueError(
            f"venue {venue} is {_MARKET_TYPES[venue]} but the broker trades {market_type}"
        )
    if order.time_in_force != "day":
        raise ValueError(
            f"time_in_force must be 'day' (DNSE has no other), got {order.time_in_force!r}"
        )
    quantity = order.quantity
    if quantity <= 0 or quantity != quantity.to_integral_value():
        raise ValueError(f"quantity must be a positive whole number, got {quantity}")
    kind = order.order_type.upper()
    if kind == "LIMIT":
        kind = "LO"
    elif kind == "MARKET":
        if venue not in market_orders:
            raise ValueError(f"{venue} has no market order type; use 'limit'")
        kind = market_orders[venue]
    if kind not in ORDER_TYPES[venue]:
        raise ValueError(
            f"order_type {order.order_type!r} is not supported on {venue}; "
            f"DNSE lists {sorted(ORDER_TYPES[venue])}"
        )
    if kind in ("LO", "PLO"):
        if order.price is None or order.price <= 0:
            raise ValueError(f"{kind} orders need a positive price")
        if market_type == "STOCK" and order.price != order.price.to_integral_value():
            raise ValueError(f"stock prices are whole VND (not thousands), got {order.price}")
        price: Any = (
            int(order.price)
            if order.price == order.price.to_integral_value()
            else float(order.price)
        )
    else:
        if order.price is not None:
            raise ValueError(f"{kind} orders take no price")
        price = 0
    body = {
        "symbol": ticker.upper(),
        "side": "NB" if order.side is Side.BUY else "NS",
        "orderType": kind,
        "price": price,
        "quantity": int(quantity),
        "loanPackageId": loan_package_id,
    }
    return venue, body


_STATES = {
    "pending": OrderState.SUBMITTED,
    "pendingnew": OrderState.SUBMITTED,
    "new": OrderState.ACCEPTED,
    "partiallyfilled": OrderState.PARTIALLY_FILLED,
    "filled": OrderState.FILLED,
    "canceled": OrderState.CANCELED,
    "cancelled": OrderState.CANCELED,
    "rejected": OrderState.REJECTED,
    "expired": OrderState.EXPIRED,
    "doneforday": OrderState.EXPIRED,
}
_PENDING = {"pendingreplace": "pending_replace", "pendingcancel": "pending_cancel"}


class _FillTracker:
    """Derive per-fill ``FillEvent``s from DNSE's cumulative ``fillQuantity``/``averagePrice``."""

    def __init__(self) -> None:
        self._seen: dict[str, tuple[Decimal, Decimal]] = {}  # order id -> (filled, notional)

    def seed(self, order_id: str, filled: Decimal, notional: Decimal) -> None:
        """Start ``order_id`` at ``filled`` units worth ``notional`` (an earlier run's fills)."""
        self._seen[order_id] = (filled, notional)

    def update(
        self, order_id: str, filled: Decimal, average: Decimal
    ) -> tuple[Decimal, Decimal] | None:
        before_qty, before_notional = self._seen.get(order_id, (Decimal(0), Decimal(0)))
        if filled <= before_qty:
            return None
        if average <= 0:
            raise AdapterError(f"DNSE order {order_id} filled {filled} without an averagePrice")
        notional = average * filled
        self._seen[order_id] = (filled, notional)
        delta = filled - before_qty
        return delta, (notional - before_notional) / delta


def order_events(
    payload: Mapping[str, Any],
    *,
    instrument: str,
    client_order_id: str,
    fills: _FillTracker,
    ts_init: int,
    logged: set[str] | None = None,
) -> list[Event]:
    """Map a DNSE order event/response to a ``FillEvent`` (new volume) and an ``OrderEvent``.

    The fill comes from the cumulative ``fillQuantity`` whatever the status.  A status this
    adapter does not map leaves the order's state as it is: instead of the ``OrderEvent`` it
    gives a warning ``LogEvent`` with the raw value, once per value when ``logged`` holds the
    statuses already named (it is updated)."""
    order_id = str(_need(payload, "id"))
    status = str(_need(payload, "orderStatus"))
    key = status.lower()
    quantity = _size(_need(payload, "quantity"), "quantity")
    filled = _size(payload.get("fillQuantity") or 0, "fillQuantity")
    reason = ""
    state: OrderState | None = None
    if key in _PENDING:
        state = OrderState.PARTIALLY_FILLED if filled > 0 else OrderState.ACCEPTED
        reason = _PENDING[key]
    elif key in _STATES:
        state = _STATES[key]
    stamp = payload.get("modifiedDate") or payload.get("createdDate")
    ts_event = ts_ns(stamp, "modifiedDate") if stamp else ts_init
    side = Side.BUY if payload.get("side") == "NB" else Side.SELL
    price = g.dec(payload.get("price") or 0, "price")
    out: list[Event] = []
    average = g.dec(payload.get("averagePrice") or 0, "averagePrice")
    delta = fills.update(order_id, filled, average)
    if delta is not None:
        out.append(
            FillEvent(
                ts_event=ts_event,
                ts_init=ts_init,
                client_order_id=client_order_id,
                instrument=instrument,
                side=side,
                price=_tidy(delta[1]),
                quantity=_tidy(delta[0]),
                trade_id=f"{order_id}:{_tidy(filled)}",
            )
        )
    if state is None:
        if logged is None or status not in logged:
            if logged is not None:
                logged.add(status)
            message = f"unmapped DNSE order status {status!r} for order {order_id}: state unchanged"
            out.append(_log("warning", message, ts_init))
        return out
    out.append(
        OrderEvent(
            ts_event=ts_event,
            ts_init=ts_init,
            client_order_id=client_order_id,
            instrument=instrument,
            state=state,
            side=side,
            quantity=quantity,
            order_type=str(payload.get("orderType") or ""),
            price=_tidy(price) if price > 0 else None,
            filled=filled,
            venue_order_id=order_id,
            reason=reason or str(payload.get("rejectReason") or ""),
        )
    )
    return out


def position_event(
    payload: Mapping[str, Any], *, instrument: str, market_type: str, ts_init: int
) -> PositionEvent:
    """Map one DNSE position (REST row or WebSocket event) to a ``PositionEvent``.

    Short derivative positions (``side`` NS) are negative.  ``settled`` is ``tradeQuantity``
    ("quantity that can be sold") for stocks and the open quantity for derivatives.
    ``realized_pnl`` is 0: DNSE reports no realised P&L per position.
    """
    sign = -1 if payload.get("side") == "NS" else 1
    open_qty = _size(payload.get("openQuantity") or 0, "openQuantity")
    if market_type == "STOCK" and payload.get("tradeQuantity") is not None:
        settled = _size(payload["tradeQuantity"], "tradeQuantity")
    else:
        settled = open_qty
    stamp = payload.get("modifiedDate")
    return PositionEvent(
        ts_event=ts_ns(stamp, "modifiedDate") if stamp else ts_init,
        ts_init=ts_init,
        instrument=instrument,
        quantity=open_qty * sign,
        average_price=_tidy(g.dec(payload.get("costPrice") or 0, "costPrice")),
        settled=settled * sign,
    )


class DnseBroker:
    """DNSE trading over REST (orders) and the WebSocket gateway (order/position events).

    One broker trades one market: ``market_type`` ``"STOCK"`` (HOSE/HNX/UPCoM) or
    ``"DERIVATIVE"`` (HNXDS).  The default hosts are DNSE production: orders are real, so
    ``info.paper_trading`` is false and a node sends to them only in ``live`` mode.
    ``sandbox=True`` uses the sandbox hosts and sandbox credentials (orders move through their
    life cycle automatically there); only such an instance declares ``paper_trading``.

    DNSE orders carry no client id: reports are matched by the venue order id the POST reply
    names.  A report of an unknown venue id that arrives while submits are in flight waits for
    their replies (the stream can be faster than the reply); reports behind it wait too.
    ``restore_orders`` matches the orders of an earlier run by their journaled venue id, and
    their update history (``GET /accounts/{no}/executions/{orderId}``) gives what they filled
    while no run listened, one fill per update at the time DNSE recorded it.  The account
    number comes from ``account_no`` or ``DNSE_ACCOUNT_NO``, the loan package from
    ``loan_package_id`` or ``DNSE_LOAN_PACKAGE_ID`` (never guessed: it decides margin use; list
    them with :meth:`loan_packages`), the trading token from ``DNSE_TRADING_TOKEN`` or
    :meth:`create_trading_token`.
    """

    info = ProviderInfo(
        name="dnse-trading",
        title="DNSE LightSpeed OpenAPI trading (orders, positions, sandbox)",
        markets=("vn.hose", "vn.hnx", "vn.upcom", "vn.vn30f"),
        data=False,
        streaming=True,
        trading=True,
        paper_trading=False,
        requires_key=True,
        free_tier="DNSE brokerage account with LightSpeed API enabled; a separate sandbox exists",
        terms_url="https://www.dnse.com.vn/dieu-khoan-dich-vu",
        docs_url="https://developers.dnse.com.vn/docs/guide/trading-api/trading_order/",
        env=(KEY_ENV, SECRET_ENV, ACCOUNT_ENV, TOKEN_ENV, LOAN_ENV),
        extras=("live",),
        verified="",
        time_in_force=("day",),
        limit_only=tuple(sorted(set(ORDER_TYPES) - set(MARKET_ORDER))),
        notes=(
            "real orders by default (DNSE production, mode 'live'); only an instance created "
            "with sandbox=True declares paper trading",
            "order types per exchange: HOSE ATO/ATC/LO/MTL, HNX ATC/LO/MAK/MOK/MTL/PLO, UPCoM LO",
            "generic 'market' maps to MTL; only time_in_force 'day'; STOP/OCO/BOND not supported",
            "trading prices are VND; stock prices must be whole VND (thousands are refused)",
            "DNSE orders carry no client id: ids are matched in memory, so cancel() only knows "
            "orders submitted by this instance or restored with their venue id; foreign order "
            "ids appear as 'dnse:<id>'",
            "fills are derived from the cumulative fillQuantity/averagePrice of order events; "
            "after a restart, restored orders replay their update history first",
            "fees are 0 and position realized_pnl is 0 (not reported by the API)",
            "account(): STOCK cash=availableCash, equity=totalCash-totalDebt (holdings excluded), "
            "buying_power=availableCash (margin power is per symbol: use the ppse endpoint)",
            "WebSocket position events are per symbol and loan package; REST positions() merges",
        ),
    )

    def __init__(
        self,
        account_no: str | None = None,
        *,
        market_type: str = "STOCK",
        sandbox: bool = False,
        loan_package_id: int | None = None,
        encoding: str = "json",
        date_header: str = "Date",
        max_reconnects: int | None = None,
    ) -> None:
        if market_type not in ("STOCK", "DERIVATIVE"):
            raise ValueError("market_type must be 'STOCK' or 'DERIVATIVE'")
        if encoding not in ("json", "msgpack"):
            raise ValueError(f"encoding must be 'json' or 'msgpack', got {encoding!r}")
        self.market_type = market_type
        self.encoding = encoding
        if sandbox:
            self.info = replace(type(self).info, paper_trading=True)
        self._account = account_no
        self._loan = loan_package_id
        self._ws_url = SANDBOX_WS_URL if sandbox else WS_URL
        self._rest = _Rest(SANDBOX_REST_URL if sandbox else REST_URL, _version(), date_header)
        self._max_reconnects = max_reconnects
        self._token: str | None = None
        self._token_expiry: float | None = None
        self._pump = g.EventPump()
        self._fills = _FillTracker()
        self._by_client: dict[str, tuple[str, OrderRequest]] = {}
        self._by_venue: dict[str, tuple[str, str]] = {}  # venue id -> (client id, instrument)
        self._venues: dict[str, str] = {}
        self._sending: set[asyncio.Future[None]] = set()  # submits waiting for their POST reply
        self._unread: set[str] = set()  # venue ids of restored orders whose history is unread
        self._reading = asyncio.Lock()
        self._unmapped: set[str] = set()  # order statuses already logged as unmapped

    # -- configuration -----------------------------------------------------------------

    def _account_no(self) -> str:
        return self._account or credential(ACCOUNT_ENV) or ""

    def _loan_package(self) -> int:
        if self._loan is not None:
            return self._loan
        value = credential(LOAN_ENV, required=False)
        if value is None:
            raise MissingCredentials(
                f"set the environment variable {LOAN_ENV} (list packages with loan_packages())"
            )
        try:
            return int(value)
        except ValueError:
            raise MissingCredentials(f"{LOAN_ENV} must be an integer loan package id") from None

    def _trading_token(self) -> str:
        if self._token is not None:
            if self._token_expiry is not None and time.monotonic() >= self._token_expiry:
                raise AdapterError("DNSE trading token expired (8 h); call create_trading_token()")
            return self._token
        token = credential(TOKEN_ENV, required=False)
        if token is None:
            raise MissingCredentials(
                f"set the environment variable {TOKEN_ENV} or call create_trading_token()"
            )
        return token

    def _call(self, method: str, path: str, **kwargs: Any) -> Any:
        return self._rest.call(method, path, **kwargs)

    def _trading_call(self, method: str, path: str, **kwargs: Any) -> Any:
        headers = {"trading-token": self._trading_token()}
        return self._rest.call(method, path, headers=headers, **kwargs)

    # -- authentication helpers ---------------------------------------------------------

    async def request_email_otp(self) -> None:
        """Ask DNSE to email a one-time passcode (``POST /registration/send-email-otp``)."""
        await asyncio.to_thread(self._call, "POST", "/registration/send-email-otp")

    async def create_trading_token(self, otp_type: str, passcode: str) -> None:
        """Exchange an OTP for the 8-hour trading token (kept in memory only).

        ``otp_type`` is ``"email_otp"`` or ``"smart_otp"``; the sandbox accepts passcode 666666.
        """
        if otp_type not in ("email_otp", "smart_otp"):
            raise ValueError("otp_type must be 'email_otp' or 'smart_otp'")
        reply = await asyncio.to_thread(
            self._call,
            "POST",
            "/registration/trading-token",
            body={"otpType": otp_type, "passcode": passcode},
        )
        token = reply.get("tradingToken") if isinstance(reply, dict) else None
        if not token:
            raise AdapterError("DNSE did not return a tradingToken")
        self._token = str(token)
        self._token_expiry = time.monotonic() + TOKEN_LIFETIME - 120

    async def loan_packages(self, symbol: str | None = None) -> list[dict[str, Any]]:
        """Loan packages usable for this account (raw rows incl. ``id``)."""
        query: dict[str, Any] = {"marketType": self.market_type}
        if symbol:
            query["symbol"] = symbol.upper()
        reply = await asyncio.to_thread(
            self._call, "GET", f"/accounts/{self._account_no()}/loan-packages", query=query
        )
        return list(reply.get("loanPackages", [])) if isinstance(reply, dict) else []

    # -- Broker protocol ---------------------------------------------------------------

    async def connect(self) -> None:
        reply = await asyncio.to_thread(self._call, "GET", "/accounts")
        accounts = reply.get("accounts", []) if isinstance(reply, dict) else []
        mine = next((a for a in accounts if str(a.get("id")) == self._account_no()), None)
        if mine is None:
            raise AdapterError("the DNSE account number is not among the accounts of this API key")
        if self.market_type == "DERIVATIVE" and not mine.get("derivativeAccount"):
            raise AdapterError("this DNSE sub-account has no derivative account")

    async def submit(self, order: OrderRequest) -> None:
        _, body = build_order(
            order, loan_package_id=self._loan_package(), market_type=self.market_type
        )
        self._trading_token()  # fail before any request when the token is missing or expired
        sent = asyncio.get_running_loop().create_future()
        self._sending.add(sent)
        try:
            await self._place(order, body)
        finally:  # the venue id is known (or never will be): reports waiting for it go on
            self._sending.discard(sent)
            sent.set_result(None)

    async def _place(self, order: OrderRequest, body: dict[str, Any]) -> None:
        path = f"/accounts/{self._account_no()}/orders"
        try:
            placed = await asyncio.to_thread(
                self._trading_call,
                "POST",
                path,
                query={"marketType": self.market_type, "orderCategory": "NORMAL"},
                body=body,
            )
        except AdapterError as exc:
            status, detail = g.http_failure(exc)
            if g.ambiguous_submit(exc, status):
                raise UnknownOutcome(str(exc)) from None
            if status not in (400, 422):
                raise
            now = g.now_ns()
            self._pump.put(
                OrderEvent(
                    ts_event=now,
                    ts_init=now,
                    client_order_id=order.client_order_id,
                    instrument=order.instrument,
                    state=OrderState.REJECTED,
                    side=order.side,
                    quantity=order.quantity,
                    order_type=body["orderType"],
                    price=order.price,
                    reason=g.json_message(detail),
                )
            )
            return
        if not isinstance(placed, dict) or not placed.get("id"):
            raise UnknownOutcome("DNSE submit reply lacks an order id; check the broker account")
        venue_id = str(placed["id"])
        self._by_client[order.client_order_id] = (venue_id, order)
        self._by_venue[venue_id] = (order.client_order_id, order.instrument)
        now = g.now_ns()
        self._pump.put(
            OrderEvent(
                ts_event=now,
                ts_init=now,
                client_order_id=order.client_order_id,
                instrument=order.instrument,
                state=OrderState.SUBMITTED,
                side=order.side,
                quantity=order.quantity,
                order_type=body["orderType"],
                price=order.price,
                venue_order_id=venue_id,
            )
        )

    def restore_orders(self, orders: Sequence[RestoredOrder]) -> None:
        """Match the reports of the orders an earlier run left working by their venue id, and
        start their fill tracking at what was booked.  An order whose venue id was never
        reported cannot be matched (DNSE orders carry no client id) and is skipped.  What a
        matched order did while no run listened is read later (:meth:`_catch_up`)."""
        for order in orders:
            venue, _ = split_instrument(order.instrument)
            if _MARKET_TYPES.get(venue) != self.market_type:
                raise ValueError(
                    f"restored order {order.client_order_id}: instrument {order.instrument!r} is "
                    f"not a DNSE {self.market_type} instrument"
                )
            vid = order.venue_order_id
            if not vid:
                continue
            request = OrderRequest(
                client_order_id=order.client_order_id,
                instrument=order.instrument,
                side=order.side,
                quantity=order.quantity,
                order_type=order.order_type,
                price=order.price,
            )
            self._by_client[order.client_order_id] = (vid, request)
            self._by_venue[vid] = (order.client_order_id, order.instrument)
            self._fills.seed(vid, order.filled, order.filled_notional)
            self._unread.add(vid)

    async def _catch_up(self, venue_ids: Sequence[str], now: int) -> list[Event]:
        """The fills and the present state of restored orders, from DNSE's record of each
        order's updates (``GET /accounts/{no}/executions/{orderId}``: one report per update with
        the cumulative ``fillQuantity`` and ``averagePrice`` and its ``modifiedDate``).

        DNSE reports cumulative fills, so the first stream report of a restored order would fold
        every fill made while no run listened into one fill stamped at that report, and book
        again what the broker positions read at start already hold.  The reports are replayed
        through the fill tracker in time order instead: each fill keeps the time DNSE recorded,
        and the runtime books only the fills stamped after the instant its ledger was seeded
        from the broker's positions.  Each order is read once: by the first :meth:`positions`
        after the restore, right after the positions themselves (a fill between the two reads
        is then stamped after the seed and booked once), or by the order's first stream report
        if that comes first (the stream then delivers every later update).  A failed read
        raises: the order's fills could not be told from those the positions hold; check the
        order at DNSE."""
        out: list[Event] = []
        async with self._reading:
            for vid in venue_ids:
                if vid not in self._unread:
                    continue
                client, _ = self._by_venue[vid]
                try:
                    raw = await asyncio.to_thread(
                        self._call,
                        "GET",
                        f"/accounts/{self._account_no()}/executions/{quote(vid, safe='')}",
                        query={"marketType": self.market_type, "orderCategory": "NORMAL"},
                    )
                except AdapterError as exc:
                    raise AdapterError(
                        f"cannot read DNSE order {vid} ({client}), which an earlier run left "
                        f"working: {exc}; its fills while the node was down cannot be told from "
                        "those the broker positions hold.  Check the order at DNSE; with the "
                        "node stopped, resolve_journal_order closes a finished one"
                    ) from None
                out += self._replay(vid, raw, now)
                self._unread.discard(vid)
        return out

    def _replay(self, vid: str, raw: Any, now: int) -> list[Event]:
        """Fills (and unmapped-status warnings) of the update reports of order ``vid`` in time
        order, then its present state.  A report without an ``id`` is one of ``vid``'s (the API
        lists only that order's updates); one naming another order is refused."""
        if not isinstance(raw, Mapping) or str(raw.get("id")) != vid:
            raise AdapterError(f"DNSE executions of order {vid}: the reply is not that order")
        reports = raw.get("reports") or []
        if not isinstance(reports, list) or not all(isinstance(r, Mapping) for r in reports):
            raise AdapterError(
                f"DNSE executions of order {vid}: 'reports' is not a list of reports"
            )
        client, instrument = self._by_venue[vid]
        timed: list[tuple[int, int, dict[str, Any]]] = []
        for n, report in enumerate(reports):
            named = report.get("id")
            if named not in (None, "") and str(named) != vid:
                raise AdapterError(
                    f"DNSE executions of order {vid}: report {n} belongs to order {named}"
                )
            stamp = ts_ns(_need(report, "modifiedDate"), "modifiedDate")
            timed.append((stamp, n, {**report, "id": vid}))
        out: list[Event] = []
        for _, _, report in sorted(timed):
            events = order_events(
                report, instrument=instrument, client_order_id=client, fills=self._fills,
                ts_init=now, logged=self._unmapped,
            )  # fmt: skip
            out += [e for e in events if not isinstance(e, OrderEvent)]
        return out + order_events(
            raw, instrument=instrument, client_order_id=client, fills=self._fills, ts_init=now,
            logged=self._unmapped,
        )  # fmt: skip

    async def cancel(self, client_order_id: str) -> None:
        known = self._by_client.get(client_order_id)
        if known is None:
            raise AdapterError(
                f"unknown client_order_id {client_order_id!r}: DNSE orders have no client id, "
                "only orders submitted by this broker instance or restored with their venue id "
                "can be cancelled by it"
            )
        await asyncio.to_thread(
            self._trading_call,
            "DELETE",
            f"/accounts/{self._account_no()}/orders/{known[0]}",
            query={"marketType": self.market_type, "orderCategory": "NORMAL"},
        )

    async def amend(
        self,
        client_order_id: str,
        *,
        price: Decimal | None = None,
        quantity: Decimal | None = None,
    ) -> None:
        """Modify a live LO order (``PUT /accounts/{no}/orders/{id}``).

        Stocks accept price and quantity together; derivatives exactly one of them per request.
        """
        known = self._by_client.get(client_order_id)
        if known is None:
            raise AdapterError(
                f"unknown client_order_id {client_order_id!r}: only orders submitted by this "
                "broker instance can be amended by it"
            )
        if price is None and quantity is None:
            raise ValueError("pass price and/or quantity")
        if self.market_type == "DERIVATIVE" and price is not None and quantity is not None:
            raise ValueError("derivative orders change either price or quantity per request")
        body: dict[str, Any] = {}
        if price is not None:
            if price <= 0:
                raise ValueError("price must be positive")
            whole = price == price.to_integral_value()
            if self.market_type == "STOCK" and not whole:
                raise ValueError(f"stock prices are whole VND (not thousands), got {price}")
            body["price"] = int(price) if whole else float(price)
        if quantity is not None:
            if quantity <= 0 or quantity != quantity.to_integral_value():
                raise ValueError(f"quantity must be a positive whole number, got {quantity}")
            body["quantity"] = int(quantity)
        await asyncio.to_thread(
            self._trading_call,
            "PUT",
            f"/accounts/{self._account_no()}/orders/{known[0]}",
            query={"marketType": self.market_type, "orderCategory": "NORMAL"},
            body=body,
        )

    async def account(self) -> AccountEvent:
        raw = await asyncio.to_thread(self._call, "GET", f"/accounts/{self._account_no()}/balances")
        now = g.now_ns()
        if self.market_type == "STOCK":
            stock = _need(raw, "stock")
            cash = _size(_need(stock, "availableCash"), "availableCash")
            debt = _size(stock.get("totalDebt") or 0, "totalDebt")
            return AccountEvent(
                ts_event=now,
                ts_init=now,
                currency="VND",
                cash=cash,
                equity=_size(_need(stock, "totalCash"), "totalCash") - debt,
                buying_power=cash,
                margin_used=debt,
            )
        derivative = _need(raw, "derivative")
        remain = _size(_need(derivative, "remainSecure"), "remainSecure")
        used = _size(derivative.get("usedSecure") or 0, "usedSecure")
        return AccountEvent(
            ts_event=now,
            ts_init=now,
            currency="VND",
            cash=remain,
            equity=remain + used,
            buying_power=remain,
            margin_used=used,
        )

    def _venue_of_symbol(self, symbol: str) -> str:
        if self.market_type == "DERIVATIVE":
            return "HNXDS"
        if symbol not in self._venues:
            raw = self._call(
                "GET", f"/price/{quote(symbol, safe='')}/secdef", query={"boardId": "G1"}
            )
            item = raw[0] if isinstance(raw, list) else raw
            self._venues[symbol] = _venue_of(item)
        return self._venues[symbol]

    async def positions(self) -> list[PositionEvent]:
        raw = await asyncio.to_thread(
            self._call,
            "GET",
            f"/accounts/{self._account_no()}/positions",
            query={"marketType": self.market_type},
        )
        rows = raw.get("positions", []) if isinstance(raw, dict) else list(raw or [])
        now = g.now_ns()
        merged: dict[str, list[PositionEvent]] = {}
        for row in rows:
            if row.get("status") == "CLOSED":
                continue
            symbol = str(_need(row, "symbol"))
            venue = await asyncio.to_thread(self._venue_of_symbol, symbol)
            event = position_event(
                row,
                instrument=instrument_id(venue, symbol),
                market_type=self.market_type,
                ts_init=now,
            )
            merged.setdefault(event.instrument, []).append(event)
        if self._unread:  # after the positions were read: see _catch_up
            for caught in await self._catch_up(sorted(self._unread), now):
                self._pump.put(caught)
        return [_merge(events) for events in merged.values()]

    async def _updates(self) -> AsyncIterator[Event]:
        enc = self.encoding
        market = self.market_type
        subscribe = {
            "action": "subscribe",
            "channels": [
                {"name": f"order.{market}.{enc}", "symbols": []},
                {"name": f"position.{market}.{enc}", "symbols": []},
            ],
        }
        async for item in messages(
            self._ws_url, [subscribe], encoding=enc, max_reconnects=self._max_reconnects
        ):
            now = g.now_ns()
            if item is RECONNECTED:
                yield _log(
                    "warning",
                    "dnse trading stream reconnected; reconcile orders and positions",
                    now,
                )
                continue
            for event in await self._map_update(item, now):
                yield event

    async def _map_update(self, item: Mapping[str, Any], now: int) -> list[Event]:
        kind = item.get("T")
        if kind in ("do", "eo"):
            payload = item.get("order", item)
        elif kind in ("dp", "ep"):
            payload = item.get("position", item)
        else:
            payload = item
        if "orderStatus" in payload:
            venue_id = str(_need(payload, "id"))
            known = self._by_venue.get(venue_id)
            if known is None and self._sending:
                # The stream can report an order before its POST reply names it.
                await asyncio.wait(set(self._sending))
                known = self._by_venue.get(venue_id)
            if known is None:
                symbol = str(_need(payload, "symbol"))
                venue = await asyncio.to_thread(self._venue_of_symbol, symbol)
                known = (f"dnse:{venue_id}", instrument_id(venue, symbol))
            caught = await self._catch_up([venue_id], now) if venue_id in self._unread else []
            return caught + order_events(
                payload,
                instrument=known[1],
                client_order_id=known[0],
                fills=self._fills,
                ts_init=now,
                logged=self._unmapped,
            )
        if "openQuantity" in payload or "accumulateQuantity" in payload:
            symbol = str(_need(payload, "symbol"))
            venue = await asyncio.to_thread(self._venue_of_symbol, symbol)
            return [
                position_event(
                    payload,
                    instrument=instrument_id(venue, symbol),
                    market_type=self.market_type,
                    ts_init=now,
                )
            ]
        return [_log("warning", f"unrecognised DNSE trading message T={kind!r}", now)]

    async def events(self) -> AsyncIterator[Event]:
        self._pump.start(self._updates)
        async for event in self._pump.iterate():
            yield event

    async def close(self) -> None:
        await self._pump.close()


def _merge(events: list[PositionEvent]) -> PositionEvent:
    if len(events) == 1:
        return events[0]
    quantity = sum((e.quantity for e in events), Decimal(0))
    notional = sum((e.quantity * e.average_price for e in events), Decimal(0))
    first = events[0]
    return PositionEvent(
        ts_event=max(e.ts_event for e in events),
        ts_init=first.ts_init,
        instrument=first.instrument,
        quantity=quantity,
        average_price=_tidy(notional / quantity) if quantity else Decimal(0),
        settled=sum((e.settled for e in events), Decimal(0)),
    )
