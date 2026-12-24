"""SSI FastConnect V3: Vietnamese market data (``SsiData``) and trading (``SsiBroker``).

Sources (read 2026-11-20): developers.ssi.com.vn (API reference: auth-token / auth-refresh /
auth-requestOtp, data-ohlc, data-masterData, data-securitiesByBoard, trade-order-place /
modify / cancel, trade-orderBook, trade-position, trade-accountBalance, trade-ppmmrAccount,
account-info, WebSocket: Kết nối, Heartbeat, Sub/Unsub Market Data and Trading Data, order
status flow, terms and environments) and the official ``SSI-Securities-Inc/ssi-sdk-python`` 3.3.2
for what the pages leave open (RSA signature format, WebSocket headers, topic syntax).

**Units.**  SSI is inconsistent across endpoints and the portal does not always state the unit.
What the docs say or show, and what this module does with it:

* WebSocket ``trade`` ``p/o/h/l/a`` are documented "đồng" (VND): kept as VND (``trade_price_scale``
  = 1).
* REST OHLC / securities summary and WebSocket ``quote``, ``put``, ``oddlot``, ``market``
  (ceiling/floor/ref) are shown in **thousands of VND** in the docs' samples (``45.50`` with
  volume x price = value confirms it for the REST summary): multiplied by 1000
  (``quote_price_scale`` / ``REST_PRICE_SCALE``).  The quote/market unit is inferred from the
  samples, not stated: override the constructor scales if live data disagrees.
* Trading API prices (orders, fills, positions) are VND.  Derivative prices are index points and
  are never scaled.

**Instruments.**  ``VENUE:SYMBOL`` with ``HOSE``, ``HNX``, ``UPCOM`` and ``HNXDS`` (VN30 futures;
the WebSocket calls this board ``DER``/``DERIVATIVES``).  Stream and bar calls need the venue
prefix because SSI messages carry no exchange.  Contracts listed since KRX (2025-05-05) have an
exchange code like ``41I1GC000`` besides the old name ``VN30F2612``; which of the two SSI's API
and stream use is not documented, so orders go out with the code you give, and a message that
names the other code of a contract you subscribed or traded is that instrument's.

**Authentication.**  ``POST /api/v3/auth/token`` with ``apiKey`` + ``apiSecret`` gives a Bearer
JWT (market data); adding ``otp`` (SMS/email OTP) or ``transactionId`` (Smart OTP) gives trading
rights.  Order/modify/cancel bodies must also carry ``X-Signature`` = hex RSA PKCS#1 v1.5
SHA-256 over the exact body bytes, with the private key given as base64 of the .NET XML key
(``<RSAKeyValue>``); the signature is implemented with the standard library only (no
``cryptography`` dependency).  Refresh tokens are single use on the server: they are never
retried, and a failed refresh of a trading token needs a fresh OTP.

Credentials are read at call time: ``SSI_API_KEY``, ``SSI_API_SECRET`` (both), ``SSI_PRIVATE_KEY``,
``SSI_ACCOUNT`` and ``SSI_OTP`` (broker; ``SSI_DEVICE_ID`` optional).  The portal's V3 names are
used (apiKey/apiSecret); the pre-V3 "consumer id/secret" scheme no longer exists.  Secrets are
never logged, stored in events or put in error messages.

Nothing here was run against the real service (no key was available): ``verified`` is empty.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import math
import re
import secrets
import time
import uuid
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from datetime import UTC, date, datetime, timedelta, timezone
from decimal import Decimal
from typing import Any
from xml.etree.ElementTree import ParseError, fromstring

from vietquant.adapters import _global as g
from vietquant.adapters import vn_flows as flows
from vietquant.adapters import vn_reference as ref
from vietquant.adapters._http import RateLimiter, request
from vietquant.adapters._ws import RECONNECTED
from vietquant.adapters.base import (
    AdapterError,
    MissingCredentials,
    OrderRequest,
    ProviderInfo,
    UnknownOutcome,
    credential,
)
from vietquant.core.domain import Side
from vietquant.data.provenance import sourced, sourced_bars
from vietquant.data.sessions import daily_close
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

KEY_ENV = "SSI_API_KEY"
SECRET_ENV = "SSI_API_SECRET"
PRIVATE_KEY_ENV = "SSI_PRIVATE_KEY"
ACCOUNT_ENV = "SSI_ACCOUNT"
OTP_ENV = "SSI_OTP"
DEVICE_ENV = "SSI_DEVICE_ID"

API_URL = "https://api.ssi.com.vn"
STREAM_URL = "wss://stream.ssi.com.vn/ws/v3"
REST_PRICE_SCALE = 1000  # REST OHLC/masterdata prices are in thousands of VND
PING_SECONDS = 30.0
BACKOFF_BASE = 0.5  # seconds; reconnect delay doubles per failed attempt up to 30 s
EXPIRY_SKEW = 30.0
MAX_FRAME_BYTES = 4000  # server MaxMessageSize is 4096 bytes
MAX_CLIENT_ID = 20  # clientRequestId limit
SMART_OTP_PENDING = 401114

_ICT = timezone(timedelta(hours=7))  # Vietnam has no DST
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)

VENUES = ("HOSE", "HNX", "UPCOM", "HNXDS")
_BOARD_VENUES = {
    "HOSE": "HOSE",
    "HNX": "HNX",
    "UPCOM": "UPCOM",
    "DER": "HNXDS",
    "DERIVATIVES": "HNXDS",
}
_INTERVALS = {"1m": 60, "3m": 180, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600, "1d": 86400}
_CHANNELS = ("trades", "quotes", "book", "bars", "status")
#: ``market.FLAG`` session flags.  The V2 guide ("Trading session") lists "ATO: Opening Call
#: Auction", "LO: Continuous Trading", "ATC: Closing All Auction", "PT: Put-through", "C: Market
#: Close", "BREAK: Lunch Break", "HALT: Market Halt"; v3 says "ATO, LO, ATC, etc.".  No
#: InstrumentStatus means a lunch break: PRE_OPEN (no matching) keeps the day orders that
#: CLOSED would expire in a simulated venue.  Any other flag is logged once and changes nothing.
_SESSION_FLAGS = {
    "ATO": InstrumentStatus.AUCTION,
    "ATC": InstrumentStatus.AUCTION,
    "LO": InstrumentStatus.TRADING,
    "HALT": InstrumentStatus.HALTED,
    "C": InstrumentStatus.CLOSED,
    "BREAK": InstrumentStatus.PRE_OPEN,
}
_SYMBOL = re.compile(r"[A-Z0-9]+")
_NOT_A_PRICE = frozenset({"ATO", "ATC", "MP", "MTL", "MOK", "MAK", "PLO"})
#: sections of a subscribe acknowledgement that name refused topics; the server answers
#: ``status: ok`` even then (SDK: ". Invalid: ...", ". Denied (scope): ...", ". Rejected
#: (subscription limit reached): N topic(s)")
_ACK_REFUSED = re.compile(r"\b(Invalid|Denied|Rejected)\b")
#: HTTP 409 codes of a plain refusal (error codes page): 409102 "Insufficient Buying Power",
#: 409103 "Insufficient Account Balance".  409100 "Duplicate request — already submitted earlier
#: with the same RequestId" says an order may exist, so it stays an unknown outcome.
_REFUSED_409 = frozenset({409102, 409103})
BOOK_PAGE_SIZE = 100  # rows per orderBook page; pages are read until one comes back empty
BOOK_PAGES = 50  # at most this many pages are read for one order_status

#: order types per venue.  The V2 order type table says "MP - only applied for HOSE", "MTL -
#: only applied for HNX, UPCOM, Derivatives" (MOK and MAK the same), SSI's HNX rules page lists
#: LO, MTL, MOK, MAK and its derivatives FAQ describes MTL; the SDK calls MTL the HOSE and MP
#: the HNX/UPCoM market order.  Since KRX (2025-05-05) HOSE takes MTL as well (DNSE's table).
#: UPCoM takes LO only (exchange rule, as DNSE documents).  MP stays accepted where SSI's SDK
#: names it; the generic "market" is MTL everywhere, the best evidence: confirm it with one lot.
ORDER_TYPES = {
    "HOSE": frozenset({"LO", "ATO", "ATC", "MTL", "MP"}),
    "HNX": frozenset({"LO", "ATC", "MP", "MTL", "MOK", "MAK", "PLO"}),
    "UPCOM": frozenset({"LO"}),
    "HNXDS": frozenset({"LO", "ATO", "ATC", "MTL", "MP", "MOK", "MAK"}),
}
MARKET_ORDER = {"HOSE": "MTL", "HNX": "MTL", "HNXDS": "MTL"}  # generic "market" -> venue type

_INFO = ProviderInfo(
    name="ssi",
    title="SSI FastConnect V3 market data (HOSE, HNX, UPCoM, VN30F)",
    markets=("vn.hose", "vn.hnx", "vn.upcom", "vn.vn30f"),
    data=True,
    streaming=True,
    trading=False,
    paper_trading=False,
    requires_key=True,
    free_tier=(
        "FastConnect registration for SSI account holders gives an API key and secret; no data "
        "fee is documented; daily OHLC from listing, intraday (1m-1h) for the last year, rate "
        "limits per key (HTTP 429, X-RATELIMIT-* headers), 10 WebSocket connections per key"
    ),
    terms_url="https://developers.ssi.com.vn/docs/getting-started/terms-and-environments",
    docs_url="https://developers.ssi.com.vn/docs/api-reference",
    env=(KEY_ENV, SECRET_ENV),
    extras=("live",),
    verified="",
    notes=(
        "no keyless endpoint exists: REST answers 401 Unauthorized without a token (2026-11-20)",
        "REST OHLC and WebSocket quote/market prices are x1000 (thousands of VND in the docs "
        "samples); WebSocket trade prices are VND as documented; unit inferred, see module doc",
        "bar ts = bar close; tradingDate is taken as the bar open (not stated by SSI)",
        "streamed bars are closed 1m bars synthesised when the next candle starts "
        "(trade.<sym>@1m is a forming candle); no bar is emitted without a following tick",
        "market.<sym> (ceiling/floor/ref) -> StatusEvent with the board's session state of that "
        "day (TRADING without one); market.flag ATO/ATC -> AUCTION, LO -> TRADING, HALT -> "
        "HALTED, C -> CLOSED, BREAK -> PRE_OPEN for the subscribed instruments of that board",
        "quote placeholder levels (ATO/ATC/MP) are skipped; indices, room, put, oddlot ignored",
        "response X-RATELIMIT-* headers are not exposed by the shared HTTP helper; a 429 raises",
    ),
)


# --------------------------------------------------------------------------- helpers


def _tidy(value: Decimal) -> Decimal:
    whole = value.to_integral_value()
    return whole if value == whole else value.normalize()


def _number(value: object, field: str) -> Decimal:
    if isinstance(value, str):
        value = value.replace(",", "").strip()
    return g.dec(value, field)


def _price(value: object, scale: Decimal | int, field: str) -> Decimal:
    return _tidy(_number(value, field) * scale)


def _size(value: object, field: str) -> Decimal:
    return _tidy(_number(value, field))


def _need(msg: Mapping[str, Any], key: str) -> Any:
    try:
        return msg[key]
    except KeyError:
        raise AdapterError(f"SSI message lacks field {key!r}") from None


def ssi_time(value: object, field: str = "time") -> datetime:
    """Aware datetime for SSI's ``YYYY/MM/DD HH:mm:ss`` (or ISO) strings; no zone means GMT+7."""
    if not isinstance(value, str) or not value.strip():
        raise AdapterError(f"field {field!r} is not a timestamp: {value!r}")
    text = value.strip().replace("/", "-")
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        raise AdapterError(f"field {field!r} is not a timestamp: {value!r}") from None
    return moment if moment.tzinfo else moment.replace(tzinfo=_ICT)


def _ns(moment: datetime) -> int:
    return (moment - _EPOCH) // timedelta(microseconds=1) * 1000


def _log(level: str, text: str, ts_init: int, source: str = "ssi") -> LogEvent:
    return LogEvent(ts_event=ts_init, ts_init=ts_init, level=level, message=text, source=source)


def _split(symbol: str) -> tuple[str, str]:
    try:
        venue, ticker = split_instrument(symbol)
    except ValueError:
        raise ValueError(
            f"symbol must look like 'HOSE:SSI' (venues {list(VENUES)}), got {symbol!r}"
        ) from None
    if venue not in VENUES:
        raise ValueError(f"unknown SSI venue {venue!r}; use one of {list(VENUES)}")
    return venue, ticker.upper()


def _contract(symbol: str) -> tuple[int, int] | None:
    """``(year, month)`` of a VN30 futures code, old (``VN30F2612``) or KRX (``41I1GC000``)."""
    from vietquant.markets.vn import parse_vn30f_symbol

    try:
        return parse_vn30f_symbol(symbol)
    except ValueError:
        return None


# --------------------------------------------------------------------------- signing


def _rsa_key(private_key: str) -> tuple[int, int | None, int]:
    """``(n, e, d)`` from a base64-encoded .NET XML RSA key (``e`` may be absent)."""
    try:
        root = fromstring(base64.b64decode(private_key.encode(), validate=True).decode())

        def part(tag: str) -> int | None:
            node = root.find(tag)
            if node is None or not node.text:
                return None
            return int.from_bytes(base64.b64decode(node.text), "big")

        n, e, d = part("Modulus"), part("Exponent"), part("D")
    except (ValueError, ParseError, UnicodeDecodeError):
        n = e = d = None
    if n is None or d is None:
        raise MissingCredentials(f"{PRIVATE_KEY_ENV} is not a valid base64-encoded XML RSA key")
    return n, e, d


_SHA256_DIGEST_INFO = bytes.fromhex("3031300d060960864801650304020105000420")


def sign_body(body: bytes | str, private_key: str) -> str:
    """Hex RSA PKCS#1 v1.5 SHA-256 signature of the request body (the ``X-Signature`` value).

    Pure standard library, with base blinding and a public-exponent check of the result when the
    key carries its exponent.  Raises ``MissingCredentials`` for a missing or malformed key.
    """
    if not private_key:
        raise MissingCredentials(f"set the environment variable {PRIVATE_KEY_ENV}")
    n, e, d = _rsa_key(private_key)
    data = body.encode() if isinstance(body, str) else body
    info = _SHA256_DIGEST_INFO + hashlib.sha256(data).digest()
    size = (n.bit_length() + 7) // 8
    if size < len(info) + 11:
        raise MissingCredentials(f"{PRIVATE_KEY_ENV} is too short for RSA SHA-256 signatures")
    block = b"\x00\x01" + b"\xff" * (size - len(info) - 3) + b"\x00" + info
    m = int.from_bytes(block, "big")
    if e is None:
        s = pow(m, d, n)
    else:
        while True:
            r = secrets.randbelow(n - 3) + 2
            if math.gcd(r, n) == 1:
                break
        s = pow(m * pow(r, e, n) % n, d, n) * pow(r, -1, n) % n
        if pow(s, e, n) != m:
            raise AdapterError("RSA signing failed its consistency check")
    return s.to_bytes(size, "big").hex()


# --------------------------------------------------------------------------- session


def _epoch_seconds(value: object) -> float:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0
    return number / 1000 if number >= 1e10 else number


class _Session:
    """Bearer-token session: authenticate, refresh once per refresh token, never retry."""

    def __init__(self, base_url: str, *, trading: bool, clock: Callable[[], float] = time.time):
        self._base = base_url.rstrip("/")
        self._trading = trading
        self._clock = clock
        self._limiter = RateLimiter(10.0)  # the SDK's default quota
        self._access: str | None = None
        self._expires = 0.0
        self._refresh: str | None = None
        self._refresh_expires = 0.0

    def _post(self, path: str, body: Mapping[str, Any]) -> Any:
        raw = request("POST", f"{self._base}{path}", body=dict(body), limiter=self._limiter)
        return g.loads(raw) if raw else None

    def _store(self, reply: Any) -> None:
        payload = reply.get("data", reply) if isinstance(reply, dict) else None
        if not isinstance(payload, dict) or not payload.get("accessToken"):
            raise AdapterError("SSI token response has no accessToken")
        self._access = str(payload["accessToken"])
        self._expires = _epoch_seconds(payload.get("expiresAt"))
        self._refresh = str(payload["refreshToken"]) if payload.get("refreshToken") else None
        self._refresh_expires = _epoch_seconds(payload.get("refreshExpiresAt"))

    def request_otp(self) -> str:
        """Ask SSI to send an OTP / push a Smart OTP approval; returns the transactionId."""
        key, secret = _keys()
        reply = self._post("/api/v3/auth/requestOtp", {"apiKey": key, "apiSecret": secret})
        return str((reply or {}).get("transactionId", ""))

    def authenticate(self, otp: str | None = None, transaction_id: str | None = None) -> None:
        if otp and transaction_id:
            raise ValueError("pass either otp or transaction_id, not both")
        key, secret = _keys()
        body: dict[str, Any] = {"apiKey": key, "apiSecret": secret}
        if otp:
            body["otp"] = otp
        if transaction_id:
            body["transactionId"] = transaction_id
        reply = self._post("/api/v3/auth/token", body)
        if isinstance(reply, dict) and str(reply.get("code")) == str(SMART_OTP_PENDING):
            raise AdapterError("SSI Smart OTP approval is still pending; approve it and retry")
        self._store(reply)

    def token(self) -> str:
        """A valid access token: the current one, a refreshed one, or a new keyed login.

        A trading session cannot log in again by itself (an OTP is single use): when its token
        and refresh token are gone it raises and the caller re-runs ``connect()``.
        """
        now = self._clock()
        if self._access and now < self._expires - EXPIRY_SKEW:
            return self._access
        if self._refresh and now < self._refresh_expires - EXPIRY_SKEW:
            refresh, self._refresh = self._refresh, None  # single use: never reuse it
            try:
                self._store(self._post("/api/v3/auth/refresh", {"refreshToken": refresh}))
                return self._access  # type: ignore[return-value]
            except AdapterError:
                self._access = None
                if self._trading:
                    raise AdapterError(
                        "SSI trading token refresh failed; call connect() with a new OTP"
                    ) from None
        if self._trading:
            raise AdapterError("SSI trading session has no valid token; call connect() with an OTP")
        self.authenticate()
        return self._access  # type: ignore[return-value]

    @property
    def authenticated(self) -> bool:
        return self._access is not None


def _keys() -> tuple[str, str]:
    key, secret = credential(KEY_ENV), credential(SECRET_ENV)
    assert key is not None and secret is not None
    return key, secret


class _Api:
    """Authenticated REST calls for one session."""

    def __init__(self, base_url: str, session: _Session) -> None:
        self._base = base_url.rstrip("/")
        self.session = session
        self._limiter = RateLimiter(10.0)

    def call(
        self,
        method: str,
        path: str,
        *,
        query: Mapping[str, Any] | None = None,
        body: bytes | None = None,
        extra: Mapping[str, str] | None = None,
    ) -> Any:
        headers = {"Authorization": f"Bearer {self.session.token()}"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        headers.update(extra or {})
        raw = request(
            method,
            f"{self._base}{path}",
            params=query,
            headers=headers,
            body=body,
            limiter=self._limiter,
        )
        return g.loads(raw) if raw else None


def _page_rows(reply: Any) -> list[dict[str, Any]]:
    data = reply.get("data") if isinstance(reply, dict) else reply
    if data is None:
        return []
    if not isinstance(data, list):
        raise AdapterError("SSI paged response has an unexpected shape")
    return data


# --------------------------------------------------------------------------- streaming


def _topic(kind: str, symbol: str, interval: str | None = None) -> str:
    if not _SYMBOL.fullmatch(symbol):
        raise ValueError(f"symbol must be letters and digits only, got {symbol!r}")
    return f"{kind}.{symbol}" + (f"@{interval}" if interval else "")


def build_topics(
    symbols: Sequence[str], channels: Sequence[str]
) -> tuple[list[str], dict[str, str], frozenset[str]]:
    """``(DATA topics, {symbol: venue}, channels)`` for ``SsiData.stream``."""
    if not symbols:
        raise ValueError("symbols must not be empty")
    unknown = [c for c in channels if c not in _CHANNELS]
    if unknown or not channels:
        raise AdapterError(f"SSI streams channels {list(_CHANNELS)}; unsupported: {unknown}")
    venues: dict[str, str] = {}
    for item in symbols:
        venue, ticker = _split(item)
        venues[ticker] = venue
    wanted = frozenset(channels)
    topics: list[str] = []
    for ticker in venues:
        if "trades" in wanted:
            topics.append(_topic("trade", ticker))
        if wanted & {"quotes", "book"}:
            topics.append(_topic("quote", ticker))
        if "status" in wanted:
            topics.append(_topic("market", ticker))
        if "bars" in wanted:
            topics.append(_topic("trade", ticker, "1m"))
    if "status" in wanted:
        topics.append("market.flag")
    return topics, venues, wanted


def subscribe_frames(channel: str, topics: Sequence[str]) -> list[dict[str, Any]]:
    """SUBSCRIBE frames, split so each stays under the server's 4096-byte message limit."""
    frames: list[dict[str, Any]] = []
    current: list[str] = []
    for topic in topics:
        trial = {"method": "SUBSCRIBE", "channel": channel, "topics": [*current, topic]}
        if current and len(json.dumps(trial).encode()) > MAX_FRAME_BYTES:
            frames.append({"method": "SUBSCRIBE", "channel": channel, "topics": current})
            current = []
        current.append(topic)
    if current:
        frames.append({"method": "SUBSCRIBE", "channel": channel, "topics": current})
    return frames


def _levels(raw: object, scale: Decimal | int, reverse: bool, field: str) -> tuple[BookLevel, ...]:
    if not raw:  # no levels, however the empty side is written
        return ()
    if not isinstance(raw, list):
        raise AdapterError(f"SSI quote field {field!r} is not a list of levels: {raw!r}")
    levels: list[BookLevel] = []
    for item in raw:
        if not isinstance(item, list | tuple) or len(item) < 2:
            raise AdapterError(f"SSI quote level is not [price, quantity]: {item!r}")
        if isinstance(item[0], str) and item[0].strip().upper() in _NOT_A_PRICE:
            continue  # auction/market placeholder, not a resting price
        price, size = _price(item[0], scale, "price"), _size(item[1], "quantity")
        if price > 0 and size > 0:
            levels.append(BookLevel(price=price, size=size))
    return tuple(sorted(levels, key=lambda lv: lv.price, reverse=reverse))


class _Mapper:
    """Stateful normaliser of DATA frames (needs state to close 1m candles)."""

    def __init__(
        self,
        venues: Mapping[str, str],
        wanted: frozenset[str],
        trade_scale: Decimal,
        quote_scale: Decimal,
    ) -> None:
        self.venues = dict(venues)
        self.wanted = wanted
        self.trade_scale = trade_scale
        self.quote_scale = quote_scale
        self._candles: dict[str, dict[str, Any]] = {}
        # venue -> the status of its latest flag, the flag's venue date and its time (ns)
        self._flags: dict[str, tuple[InstrumentStatus, date, int]] = {}
        self._kept: set[str] = set()  # venues whose HALT flag was kept through a reconnect
        self._logged: set[str] = set()
        # (year, month) of each subscribed futures contract -> the code it was subscribed under
        self._contracts = {
            key: symbol
            for symbol, venue in self.venues.items()
            if venue == "HNXDS" and (key := _contract(symbol)) is not None
        }

    def _venue(self, symbol: str) -> str | None:
        return self.venues.get(symbol)

    def _subscribed(self, symbol: str) -> str:
        """``symbol``, or the subscribed code of the same futures contract (the other of its
        old and KRX codes)."""
        if symbol in self.venues or not self._contracts:
            return symbol
        return self._contracts.get(_contract(symbol), symbol)  # type: ignore[arg-type]

    def _scale(self, venue: str, base: Decimal) -> Decimal | int:
        return 1 if venue == "HNXDS" else base

    def map(self, frame: Mapping[str, Any], ts_init: int) -> list[Event]:
        topic = str(frame.get("topic") or "").lower()
        data = frame.get("data")
        if not isinstance(data, Mapping):
            return []
        if topic.startswith("trade.index.") or topic.startswith("indexsummary."):
            return []
        if topic.startswith("trade."):
            if topic.endswith("@1m"):
                return self._candle(data, ts_init) if "bars" in self.wanted else []
            if topic.endswith("@5m"):
                return []
            return self._trade(data, ts_init) if "trades" in self.wanted else []
        if topic.startswith("quote."):
            return self._quote(data, ts_init)
        if topic == "market.flag":
            return self._flag(data, ts_init) if "status" in self.wanted else []
        if topic.startswith("market."):
            return self._market(data, ts_init) if "status" in self.wanted else []
        return []

    def _instrument(self, symbol: str) -> tuple[str, str] | None:
        symbol = self._subscribed(symbol)
        venue = self._venue(symbol)
        return (venue, instrument_id(venue, symbol)) if venue else None

    def _trade(self, data: Mapping[str, Any], ts_init: int) -> list[Event]:
        symbol = str(_need(data, "s"))
        found = self._instrument(symbol)
        if found is None:
            return [_log("warning", f"trade for unsubscribed symbol {symbol} dropped", ts_init)]
        venue, instrument = found
        side = {"B": Side.BUY, "S": Side.SELL}.get(str(data.get("si") or ""))
        return [
            TradeTick(
                ts_event=_ns(ssi_time(_need(data, "t"), "t")),
                ts_init=ts_init,
                instrument=instrument,
                price=_price(_need(data, "p"), self._scale(venue, self.trade_scale), "p"),
                size=_size(_need(data, "q"), "q"),
                aggressor=side,
            )
        ]

    def _quote(self, data: Mapping[str, Any], ts_init: int) -> list[Event]:
        symbol = str(_need(data, "s"))
        found = self._instrument(symbol)
        if found is None:
            return [_log("warning", f"quote for unsubscribed symbol {symbol} dropped", ts_init)]
        venue, instrument = found
        scale = self._scale(venue, self.quote_scale)
        ts_event = _ns(ssi_time(_need(data, "t"), "t"))
        bids = _levels(data.get("bids"), scale, True, "bids")
        asks = _levels(data.get("asks"), scale, False, "asks")
        out: list[Event] = []
        if "quotes" in self.wanted:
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
        if "book" in self.wanted:
            out.append(
                BookSnapshot(
                    ts_event=ts_event, ts_init=ts_init, instrument=instrument, bids=bids, asks=asks
                )
            )
        return out

    def _market(self, data: Mapping[str, Any], ts_init: int) -> list[Event]:
        symbol = str(_need(data, "s"))
        found = self._instrument(symbol)
        if found is None:
            board = _BOARD_VENUES.get(str(data.get("b") or "").upper())
            if board is None:
                return [_log("warning", f"market data for unknown symbol {symbol}", ts_init)]
            found = (board, instrument_id(board, symbol))
        venue, instrument = found
        scale = self._scale(venue, self.quote_scale)
        stamp = _need(data, "t")
        moment = ssi_time(stamp if " " in str(stamp) else f"{stamp} 00:00:00", "t")
        flag = self._flags.get(venue)  # a session flag of that day stands (HALT stays HALTED)
        if flag is not None and flag[1] != moment.astimezone(_ICT).date():
            flag = None
        return [
            StatusEvent(
                # a standing flag's status holds since the flag, not since the master data
                ts_event=_ns(moment) if flag is None else flag[2],
                ts_init=ts_init,
                instrument=instrument,
                status=InstrumentStatus.TRADING if flag is None else flag[0],
                reference=_price(_need(data, "ref"), scale, "ref"),
                floor=_price(_need(data, "fl"), scale, "fl"),
                ceiling=_price(_need(data, "ce"), scale, "ce"),
                detail="market master data (ceiling/floor/reference)"
                + ("; exchange halt kept through a reconnect" if venue in self._kept else ""),
            )
        ]

    def _flag(self, data: Mapping[str, Any], ts_init: int) -> list[Event]:
        board = str(_need(data, "b")).upper()
        flag = str(_need(data, "f")).upper()
        venue = _BOARD_VENUES.get(board)
        if venue is None:
            return [_log("warning", f"session flag for unknown board {board!r}", ts_init)]
        status = _SESSION_FLAGS.get(flag)
        if status is None:
            if flag in self._logged:
                return []
            self._logged.add(flag)
            text = f"unmapped session flag {flag!r} on {board}: status unchanged"
            return [_log("info", text, ts_init)]
        moment = ssi_time(_need(data, "t"), "t")
        ts_event = _ns(moment)
        self._flags[venue] = (status, moment.astimezone(_ICT).date(), ts_event)
        self._kept.discard(venue)
        return [
            StatusEvent(
                ts_event=ts_event,
                ts_init=ts_init,
                instrument=instrument_id(venue, symbol),
                status=status,
                detail=f"session flag {flag} on {board}",
            )
            for symbol, v in self.venues.items()
            if v == venue
        ]

    def reconnected(self, ts_init: int) -> list[Event]:
        """Forget the auction flags (the gap can have lost the flag that ended one) and report a
        neutral status for those instruments.  A break, a close and a halt stay: the risk engine
        ends them when the data shows that the exchange trades again.  A halt is said again as
        kept (``vietquant.runtime.risk.EXCHANGE_HALT_KEPT``)."""
        halts = {
            v: (f[0], f[1], ts_init)
            for v, f in self._flags.items()
            if f[0] is InstrumentStatus.HALTED
        }
        auctions = {v for v, f in self._flags.items() if f[0] is InstrumentStatus.AUCTION}
        self._kept = set(halts)
        self._flags = {v: f for v, f in self._flags.items() if v not in auctions} | halts
        kept: list[Event] = [
            StatusEvent(
                ts_event=ts_init,
                ts_init=ts_init,
                instrument=instrument_id(venue, symbol),
                status=InstrumentStatus.HALTED,
                detail="exchange halt kept through a reconnect",
            )
            for symbol, venue in self.venues.items()
            if venue in halts
        ]
        return kept + [
            StatusEvent(
                ts_event=ts_init,
                ts_init=ts_init,
                instrument=instrument_id(venue, symbol),
                status=InstrumentStatus.TRADING,
                detail="session unknown since the stream reconnected",
            )
            for symbol, venue in self.venues.items()
            if venue in auctions
        ]

    def _candle(self, data: Mapping[str, Any], ts_init: int) -> list[Event]:
        symbol = str(_need(data, "s"))
        found = self._instrument(symbol)
        if found is None:
            return [_log("warning", f"candle for unsubscribed symbol {symbol} dropped", ts_init)]
        venue, instrument = found
        start = ssi_time(_need(data, "st"), "st")
        previous = self._candles.get(symbol)
        self._candles[symbol] = {"start": start, "data": dict(data)}
        if previous is None or previous["start"] >= start:
            return []
        scale = self._scale(venue, self.trade_scale)
        last = previous["data"]
        return [
            BarEvent(
                ts_event=_ns(previous["start"]) + 60 * 1_000_000_000,
                ts_init=ts_init,
                instrument=instrument,
                interval="1m",
                open=_price(_need(last, "o"), scale, "o"),
                high=_price(_need(last, "h"), scale, "h"),
                low=_price(_need(last, "l"), scale, "l"),
                close=_price(_need(last, "c"), scale, "c"),
                volume=_size(_need(last, "v"), "v"),
            )
        ]


def _open(url: str, headers: Mapping[str, str]) -> Any:
    """Open the WebSocket (patched in tests); needs the ``live`` extra."""
    try:
        import websockets
    except ImportError:
        raise AdapterError(
            f"streaming needs the live extra: {extra_install_command('live')}"
        ) from None
    return websockets.connect(
        url, additional_headers=dict(headers), ping_interval=None, max_size=2**24
    )


async def _heartbeat(ws: Any) -> None:
    try:
        while True:
            await asyncio.sleep(PING_SECONDS)
            await ws.send(json.dumps({"method": "ping_pong", "channel": "HEARTBEAT"}))
    except asyncio.CancelledError:
        raise
    except Exception:  # socket closed: the reader reconnects and starts a new heartbeat
        return


async def frames(
    url: str,
    token: Callable[[], str],
    subscriptions: Sequence[Mapping[str, Any]],
    *,
    max_reconnects: int | None = None,
) -> AsyncIterator[Any]:
    """Authenticated SSI stream: yield data frames (``dict``) and ``RECONNECTED``.

    Every connect asks ``token()`` for a fresh Bearer token (the server only checks it at
    connect).  Server ``PING`` heartbeats are answered with ``PONG``, the client sends
    ``ping_pong`` every 30 s, an ``error`` acknowledgement or ``{"code", "msg"}`` rejection
    raises ``AdapterError`` (category only: the texts can name accounts), and dropped sockets
    reconnect with capped exponential backoff.  An ``ok`` acknowledgement that lists refused
    topics (``Invalid``, ``Denied``, ``Rejected (subscription limit reached)``) raises too, with
    the server's text on the DATA channel and the refusal categories on TRADING (whose topics
    name the account).  A frame with a ``topic`` or a ``type`` (the documented ``fcoEvent``
    frame has no topic) is yielded.
    """
    try:
        from websockets.exceptions import WebSocketException
    except ImportError:
        raise AdapterError(
            f"streaming needs the live extra: {extra_install_command('live')}"
        ) from None
    attempt = 0
    first = True
    while True:
        bearer = await asyncio.to_thread(token)
        beat: asyncio.Task[None] | None = None
        try:
            async with _open(url, {"Authorization": f"Bearer {bearer}"}) as ws:
                for frame in subscriptions:
                    await ws.send(json.dumps(frame))
                if not first:
                    yield RECONNECTED
                first = False
                beat = asyncio.get_running_loop().create_task(_heartbeat(ws))
                async for raw in ws:
                    attempt = 0
                    message = g.loads(raw)
                    if not isinstance(message, dict):
                        continue
                    if message.get("channel") == "HEARTBEAT":
                        if str(message.get("method", "")).upper() == "PING":
                            await ws.send(
                                json.dumps(
                                    {
                                        "method": "PONG",
                                        "channel": "HEARTBEAT",
                                        "time": message.get("time"),
                                    }
                                )
                            )
                        continue
                    if "code" in message and "msg" in message and "channel" not in message:
                        raise AdapterError(f"SSI stream rejected the connection: {message['code']}")
                    if "method" in message and "status" in message and "topic" not in message:
                        channel = message.get("channel")
                        if str(message["status"]).lower() == "error":
                            raise AdapterError(
                                f"SSI stream refused {message.get('method')} on {channel}"
                            )
                        text = str(message.get("message") or "")
                        refused = sorted(set(_ACK_REFUSED.findall(text)))
                        if refused:
                            detail = text if channel == "DATA" else ", ".join(refused)
                            raise AdapterError(
                                f"SSI stream refused topics of {message.get('method')} on "
                                f"{channel}: {detail}"
                            )
                        continue
                    if "topic" not in message and "type" not in message:
                        continue  # LIST_SUBSCRIPTION reply
                    yield message
        except asyncio.CancelledError:
            raise
        except (OSError, WebSocketException) as exc:
            attempt += 1
            if max_reconnects is not None and attempt > max_reconnects:
                raise AdapterError(
                    f"SSI stream failed after {attempt - 1} retries: {type(exc).__name__}"
                ) from None
        finally:
            if beat is not None:
                beat.cancel()
        await asyncio.sleep(min(30.0, BACKOFF_BASE * 2 ** min(attempt, 10)))


# --------------------------------------------------------------------------- data provider


class SsiData:
    """SSI market data: ``bars`` and price limits over REST, ``stream`` over the WebSocket.

    ``trade_price_scale`` (default 1: documented VND) and ``quote_price_scale`` (default 1000:
    thousands of VND in the docs' samples) convert WebSocket prices to VND; derivatives are never
    scaled.  Market-data tokens need no OTP.
    """

    info = _INFO

    def __init__(
        self,
        *,
        api_url: str = API_URL,
        stream_url: str = STREAM_URL,
        trade_price_scale: Decimal | int = 1,
        quote_price_scale: Decimal | int = REST_PRICE_SCALE,
        max_reconnects: int | None = None,
    ) -> None:
        self._api = _Api(api_url, _Session(api_url, trading=False))
        self._stream_url = stream_url
        self._trade_scale = Decimal(trade_price_scale)
        self._quote_scale = Decimal(quote_price_scale)
        self._max_reconnects = max_reconnects

    def bars(self, symbol: str, interval: str, start: datetime, end: datetime) -> Table:
        """Historical bars from ``GET /api/v3/data/ohlc`` (close-stamped; prices in VND).

        ``symbol`` is ``HOSE:SSI``-style.  Intervals: 1m, 3m, 5m, 15m, 30m, 1h (last year only)
        and 1d.  An intraday ``tradingDate`` is taken as the bar open, so
        ``ts = tradingDate + interval``; a daily bar is stamped at 15:00 Vietnam time (08:00 UTC)
        of its trading date, the Vietnamese daily close of :mod:`vietquant.data.sessions`.
        """
        start, end = g.check_window(start, end)
        if interval not in _INTERVALS:
            raise ValueError(f"interval must be one of {sorted(_INTERVALS)}, got {interval!r}")
        seconds = _INTERVALS[interval]
        venue, ticker = _split(symbol)
        scale = 1 if venue == "HNXDS" else REST_PRICE_SCALE
        first = (start - timedelta(seconds=seconds)).astimezone(_ICT)
        last = end.astimezone(_ICT)
        daily = interval == "1d"
        pattern = "%Y/%m/%d" if daily else "%Y/%m/%d %H:%M:%S"
        page_size = 1000
        rows: list[tuple[Any, ...]] = []
        for index in range(1, 10_000):
            reply = self._api.call(
                "GET",
                "/api/v3/data/ohlc",
                query={
                    "symbol": ticker,
                    "from": first.strftime(pattern),
                    "to": last.strftime(pattern),
                    "timeFrame": interval,
                    "pageIndex": index,
                    "pageSize": page_size,
                },
            )
            data = _page_rows(reply)
            rows.extend(_ohlc_row(item, scale, seconds) for item in data)
            if len(data) < page_size:
                break
        fetched = datetime.now(UTC)
        return sourced_bars(
            g.bars_table(symbol, rows, start, end),
            seconds,
            source="ssi",
            endpoint="/api/v3/data/ohlc",
            params={
                "symbol": symbol,
                "interval": interval,
                "from": start.isoformat(),
                "to": end.isoformat(),
            },
            fetched_at=fetched,
        )

    def price_limits(self, symbols: Sequence[str] | None = None) -> list[StatusEvent]:
        """Latest ceiling/floor/reference per symbol (``GET /api/v3/data/masterdata``).

        ``symbols`` filters client-side (the endpoint has no symbol filter); the unit is taken
        to be thousands of VND like the streamed ``market`` messages.
        """
        wanted = {_split(s)[1] for s in symbols} if symbols else None
        now = g.now_ns()
        out: list[StatusEvent] = []
        for index in range(1, 10_000):
            reply = self._api.call(
                "GET", "/api/v3/data/masterdata", query={"pageIndex": index, "pageSize": 1000}
            )
            data = _page_rows(reply)
            for item in data:
                symbol = str(_need(item, "symbol"))
                if wanted is not None and symbol not in wanted:
                    continue
                board = str(_need(item, "exchange")).upper()
                venue = _BOARD_VENUES.get(board)
                if venue is None:
                    raise AdapterError(f"unknown SSI exchange {board!r} in master data")
                scale = 1 if venue == "HNXDS" else REST_PRICE_SCALE
                out.append(
                    StatusEvent(
                        ts_event=_ns(ssi_time(f"{item['tradingDate']} 00:00:00", "tradingDate"))
                        if item.get("tradingDate")
                        else now,
                        ts_init=now,
                        instrument=instrument_id(venue, symbol),
                        status=InstrumentStatus.TRADING,
                        reference=_price(_need(item, "refPrice"), scale, "refPrice"),
                        floor=_price(_need(item, "floor"), scale, "floor"),
                        ceiling=_price(_need(item, "ceiling"), scale, "ceiling"),
                        detail="master data (ceiling/floor/reference)",
                    )
                )
            if len(data) < 1000:
                break
        return out

    async def stream(self, symbols: Sequence[str], channels: Sequence[str]) -> AsyncIterator[Event]:
        """Live events; ``channels`` among trades, quotes, book, bars, status."""
        topics, venues, wanted = build_topics(symbols, channels)
        mapper = _Mapper(venues, wanted, self._trade_scale, self._quote_scale)
        session = self._api.session
        skipped: set[str] = set()
        async for item in frames(
            self._stream_url,
            session.token,
            subscribe_frames("DATA", topics),
            max_reconnects=self._max_reconnects,
        ):
            now = g.now_ns()
            if item is RECONNECTED:
                yield _log("warning", "ssi stream reconnected; ticks in the gap are lost", now)
                for event in mapper.reconnected(now):
                    yield event
                continue
            try:
                events = mapper.map(item, now)
            except (AdapterError, ArithmeticError, AttributeError, TypeError, ValueError) as exc:
                why = str(exc).split(":")[0]
                if why in skipped:
                    continue
                skipped.add(why)
                events = [_log("warning", f"SSI message skipped: {exc}", now)]
            for event in events:
                yield event

    async def close(self) -> None:
        return None


def _ohlc_row(item: Mapping[str, Any], scale: int, seconds: int) -> tuple[Any, ...]:
    opened = ssi_time(_need(item, "tradingDate"), "tradingDate")
    if seconds == 86400:  # the trading date's session close, not the next local midnight
        close = daily_close(opened.astimezone(_ICT).date(), "vn")
    else:
        close = g.ns_to_datetime(_ns(opened) + seconds * 1_000_000_000)
    return (
        close,
        _price(_need(item, "open"), scale, "open"),
        _price(_need(item, "high"), scale, "high"),
        _price(_need(item, "low"), scale, "low"),
        _price(_need(item, "close"), scale, "close"),
        _size(_need(item, "volume"), "volume"),
    )


# --------------------------------------------------------------------------- reference and flows

_SUMMARY_PAGE = 100  # page size for securitiesSummary / corporateActions (docs allow 10..100)
_EVENT_SPAN_DAYS = 5  # corporateActions: "from" and "to" at most 5 days apart
_SSI_SOURCE = "ssi"
_VN_INFO = ProviderInfo(
    name="ssi-vn",
    title="SSI FastConnect V3 reference and flow data (listings, members, limits, flows)",
    markets=("vn.hose", "vn.hnx", "vn.upcom"),
    data=True,
    streaming=False,
    trading=False,
    paper_trading=False,
    requires_key=True,
    free_tier="same market-data key and rate limits as `ssi`; no extra fee documented",
    terms_url=_INFO.terms_url,
    docs_url=_INFO.docs_url,
    env=(KEY_ENV, SECRET_ENV),
    extras=(),
    verified="",
    notes=(
        "reference and flow tables (not bars): listing, index_members, industries, "
        "corporate_events, price_limits, trading_days, foreign_flow, foreign_room, "
        "proprietary_flow, block_trades; status and volume_profile are not documented by SSI",
        "built from the official docs only and run against synthetic payloads, never live",
        "index membership, listings and sector codes are current-state only; snapshot them",
        "units not stated by the docs are [unverified] and configurable (value_scale)",
    ),
)


def _opt_text(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _opt_number(value: object, field: str, scale: Decimal | int = 1) -> Decimal | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return _price(value, scale, field)


def _ticker(symbol: str) -> str:
    """Bare upper-case ticker of ``SSI`` or ``HOSE:SSI``."""
    ticker = symbol.rsplit(":", 1)[-1].strip().upper()
    if not _SYMBOL.fullmatch(ticker):
        raise ValueError(f"symbol must be letters and digits (optionally VENUE:SYMBOL): {symbol!r}")
    return ticker


def _ssi_kind(item: Mapping[str, Any]) -> str:
    """Instrument kind of a securitiesByBoard row.  The response has no security-type field:
    a covered-warrant underlying means ``cw``, an indicative NAV means ``etf`` [unverified
    inference from the field names], anything else ``stock``."""
    if _opt_text(item.get("cwUnderlyingSymbol")):
        return "cw"
    if _opt_text(item.get("iNav")):
        return "etf"
    return "stock"


class SsiVnData:
    """SSI Market Data REST as :class:`~vietquant.adapters.vn_reference.VnReference` and
    :class:`~vietquant.adapters.vn_flows.VnFlows` (``/api/v3/data/...``; needs a market-data key).

    ``publication_lag`` is added to the close of a trading day to get ``available_at`` of daily
    rows (SSI documents no publication time [unverified]); ``value_scale`` converts the value
    fields of ``securitiesSummary`` / ``indexSummary`` to VND (1: the unit is not stated in the
    docs; ``studio.sources`` assumes VND [unverified]).  Prices keep the REST convention of
    thousands of VND (x1000).

    Not documented by SSI, so ``NotAvailable``: instrument status (only the WebSocket market
    flag carries it), tick history (volume profile) and index weights (``weight`` is ``None``).
    ``index_members`` and ``listing`` serve the current state only.
    """

    info = _VN_INFO

    def __init__(
        self,
        data: SsiData | None = None,
        *,
        api_url: str = API_URL,
        publication_lag: timedelta = timedelta(0),
        value_scale: Decimal | int = 1,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._api = (data or SsiData(api_url=api_url))._api
        self._lag = publication_lag
        self._value_scale = Decimal(value_scale)
        self._clock = clock

    # ----------------------------------------------------------------- transport

    def _rows(self, path: str, query: Mapping[str, Any], *, size: int | None = None) -> list[Any]:
        """All rows of a (possibly paged) GET; an empty body (HTTP 204) is no rows."""
        if size is None:
            return _page_rows(self._api.call("GET", path, query=query))
        rows: list[Any] = []
        for index in range(1, 10_000):
            reply = self._api.call(
                "GET", path, query={**query, "pageIndex": index, "pageSize": size}
            )
            data = _page_rows(reply)
            rows.extend(data)
            pages = reply.get("pagesCount") if isinstance(reply, dict) else None
            if isinstance(pages, int) and pages > 0:
                if index >= pages:
                    break
            elif len(data) < size:
                break
        return rows

    def _cite(self, table: Any, path: str, params: Mapping[str, Any], fetched: datetime) -> Any:
        return sourced(table, source=_SSI_SOURCE, endpoint=path, params=params, fetched_at=fetched)

    def _closed(self, day: date) -> datetime:
        return ref.at(day, ref.CLOSE_TIME) + self._lag

    @staticmethod
    def _venue_scale(exchange: str) -> int:
        return 1 if exchange == "HNXDS" else REST_PRICE_SCALE

    # ----------------------------------------------------------------- reference

    def listing(self, exchange: str, kind: str = "stock") -> Table:
        """``GET /api/v3/data/securitiesByBoard?board=`` filtered to ``kind`` (see ``_ssi_kind``).

        ``future`` and ``bond`` raise ``NotAvailable``: the endpoint lists the HOSE, HNX and
        UPCoM boards only.  Prices (CW exercise price) are x1000 like the other REST prices
        [unverified unit].
        """
        board, wanted = ref.exchange_of(exchange), ref.kind_of(kind)
        if wanted in ("future", "bond"):
            raise ref.NotAvailable(
                f"SSI securitiesByBoard lists the HOSE, HNX and UPCOM boards only; no {wanted} list"
            )
        fetched = self._clock()
        path = "/api/v3/data/securitiesByBoard"
        out = []
        for item in self._rows(path, {"board": board}):
            if _ssi_kind(item) != wanted:
                continue
            out.append(
                {
                    "symbol": str(_need(item, "symbol")).upper(),
                    "exchange": board,
                    "kind": wanted,
                    "name": _opt_text(item.get("symbolNameVi")),
                    "name_en": _opt_text(item.get("symbolNameEn")),
                    "lot_size": _opt_number(item.get("lotSize"), "lotSize"),
                    "listed_date": ref.optional_day(
                        item.get("firstTradingDate"), "firstTradingDate"
                    ),
                    "last_trading_date": ref.optional_day(
                        item.get("lastTradingDate"), "lastTradingDate"
                    ),
                    "maturity_date": ref.optional_day(item.get("maturityDate"), "maturityDate"),
                    "underlying": _opt_text(item.get("cwUnderlyingSymbol")),
                    "exercise_price": _opt_number(
                        item.get("cwExercisePrice"), "cwExercisePrice", REST_PRICE_SCALE
                    ),
                    "exercise_ratio": _opt_number(item.get("cwExecutionRatio"), "cwExecutionRatio"),
                    "listed_shares": _opt_number(item.get("listedShare"), "listedShare"),
                    "index_names": None,
                    "available_at": fetched,
                }
            )
        out.sort(key=lambda r: r["symbol"])
        table = ref.build("vn_listing", ref.LISTING_COLUMNS, out)
        return self._cite(table, path, {"board": board, "kind": wanted}, fetched)

    def index_members(self, index: str, on: date | None = None) -> Table:
        """Current members of ``index`` (``GET securitiesByBoard?index=``); ``weight`` is ``None``
        (SSI documents no weights).  ``on`` other than today raises ``NotAvailable``."""
        if on is not None and on != ref.today():
            raise ref.NotAvailable(
                "SSI serves the current index membership only; read a ReferenceStore snapshot"
            )
        name = index.strip().upper()
        if not _SYMBOL.fullmatch(name):
            raise ValueError(f"index must be letters and digits, got {index!r}")
        fetched = self._clock()
        path = "/api/v3/data/securitiesByBoard"
        rows = self._rows(path, {"index": name})
        if not rows:
            raise AdapterError(f"SSI returned no members for index {name!r}; is the code right?")
        symbols = sorted({str(_need(item, "symbol")).upper() for item in rows})
        table = ref.build(
            "vn_index_members",
            ref.MEMBER_COLUMNS,
            [
                {"index": name, "symbol": s, "weight": None, "available_at": fetched}
                for s in symbols
            ],
        )
        ref.ensure(ref.check_index_members(table), f"SSI members of {name}")
        return self._cite(table, path, {"index": name}, fetched)

    def industries(self) -> Table:
        """ICB code and name per symbol from ``securitiesByBoard`` of all three boards."""
        fetched = self._clock()
        path = "/api/v3/data/securitiesByBoard"
        out = []
        for board in ref.EXCHANGES:
            for item in self._rows(path, {"board": board}):
                out.append(
                    {
                        "symbol": str(_need(item, "symbol")).upper(),
                        "exchange": board,
                        "icb_code": _opt_text(item.get("icbCode")),
                        "icb_name": _opt_text(item.get("icbName")),
                        "available_at": fetched,
                    }
                )
        out.sort(key=lambda r: (r["exchange"], r["symbol"]))
        table = ref.build("vn_industries", ref.INDUSTRY_COLUMNS, out)
        return self._cite(table, path, {"boards": list(ref.EXCHANGES)}, fetched)

    def corporate_events(self, start: date, end: date) -> Table:
        """Events from ``GET /api/v3/data/corporateActions`` for ``[start, end]``.

        The endpoint accepts at most 5 days per call, so the range is cut into windows of five
        days.  Dated events are filtered by ex-rights date; events announced but not yet dated
        come back by their execution or announcement date with ``ex_date`` and ``ratio`` empty
        (``None``).  ``available_at`` is the fetch time: the announcement time is not returned.
        """
        ref.window(start, end)
        fetched = self._clock()
        path = "/api/v3/data/corporateActions"
        seen: dict[tuple[Any, ...], dict[str, Any]] = {}
        cursor = start
        while cursor <= end:
            last = min(cursor + timedelta(days=_EVENT_SPAN_DAYS - 1), end)
            query = {"from": cursor.strftime("%Y/%m/%d"), "to": last.strftime("%Y/%m/%d")}
            for item in self._rows(path, query, size=_SUMMARY_PAGE):
                row = {
                    "symbol": str(_need(item, "symbol")).upper(),
                    "exchange": _opt_text(item.get("exchange")),
                    "title": _opt_text(item.get("eventTitle")),
                    "ex_date": ref.optional_day(item.get("exrightDate"), "exrightDate"),
                    "record_date": ref.optional_day(item.get("recordDate"), "recordDate"),
                    "issue_date": ref.optional_day(item.get("issueDate"), "issueDate"),
                    "ratio": _opt_number(item.get("ratio"), "ratio"),
                    "available_at": fetched,
                }
                key = (row["symbol"], row["title"], row["ex_date"], row["record_date"])
                seen[key] = row
            cursor = last + timedelta(days=1)
        out = sorted(
            seen.values(), key=lambda r: (r["ex_date"] or date.max, r["symbol"], r["title"] or "")
        )
        table = ref.build("vn_corporate_events", ref.EVENT_COLUMNS, out)
        params = {"from": start.isoformat(), "to": end.isoformat()}
        return self._cite(table, path, params, fetched)

    def price_limits(self, on: date | None = None, symbols: Sequence[str] | None = None) -> Table:
        """Ceiling, floor and reference per symbol for ``on`` (``GET data/masterdata``; the
        latest day when ``on`` is None).  Prices x1000 to VND, derivatives in points.  A row with
        ``ceiling < reference < floor`` order violated is refused.  ``available_at`` is 08:00
        Vietnam time of the trading day (DNSE's secdef sample is stamped 08:00 [unverified])."""
        fetched = self._clock()
        path = "/api/v3/data/masterdata"
        query: dict[str, Any] = {}
        if on is not None:
            query = {"from": on.strftime("%Y/%m/%d"), "to": on.strftime("%Y/%m/%d")}
        wanted = {_ticker(s) for s in symbols} if symbols else None
        out = []
        for item in self._rows(path, query, size=1000):
            symbol = str(_need(item, "symbol")).upper()
            if wanted is not None and symbol not in wanted:
                continue
            board = str(_need(item, "exchange")).upper()
            venue = _BOARD_VENUES.get(board)
            if venue is None:
                raise AdapterError(f"unknown SSI exchange {board!r} in master data")
            scale = self._venue_scale(venue)
            day = ref.day_of(_need(item, "tradingDate"), "tradingDate")
            out.append(
                {
                    "symbol": symbol,
                    "exchange": venue,
                    "date": day,
                    "ceiling": _price(_need(item, "ceiling"), scale, "ceiling"),
                    "floor": _price(_need(item, "floor"), scale, "floor"),
                    "reference": _price(_need(item, "refPrice"), scale, "refPrice"),
                    "available_at": ref.at(day, ref.OPEN_TIME),
                }
            )
        out.sort(key=lambda r: (r["date"], r["symbol"]))
        table = ref.build("vn_price_limits", ref.LIMIT_COLUMNS, out)
        ref.ensure(ref.check_price_limits(table), "SSI price limits")
        params = {"on": on.isoformat() if on else None}
        return self._cite(table, path, params, fetched)

    def status(self, symbols: Sequence[str]) -> Table:
        raise ref.NotAvailable(
            "SSI Data documents no instrument-status endpoint; status arrives only as the "
            "WebSocket market flag (SsiData.stream, channel 'status')"
        )

    def trading_days(self, start: date, end: date) -> Table:
        """Days with a VNINDEX summary row in ``securitiesSummary`` [unverified: SSI documents
        no calendar endpoint, so a trading day is a day the index has a summary]."""
        ref.window(start, end)
        fetched = self._clock()
        path = "/api/v3/data/securitiesSummary"
        query = {
            "index": "VNINDEX",
            "from": start.strftime("%Y/%m/%d"),
            "to": end.strftime("%Y/%m/%d"),
        }
        days = {
            ref.day_of(_need(item, "tradingDate"), "tradingDate")
            for item in self._rows(path, query, size=_SUMMARY_PAGE)
        }
        rows = [
            {"date": d, "available_at": self._closed(d)} for d in sorted(days) if start <= d <= end
        ]
        table = ref.build("vn_trading_days", ref.DAY_COLUMNS, rows)
        return self._cite(table, path, query, fetched)

    # ----------------------------------------------------------------- flows

    def _summary(
        self, symbol: str, start: date, end: date
    ) -> tuple[str, list[dict[str, Any]], dict]:
        ref.window(start, end)
        ticker = _ticker(symbol)
        query = {
            "symbol": ticker,
            "from": start.strftime("%Y/%m/%d"),
            "to": end.strftime("%Y/%m/%d"),
        }
        rows = self._rows("/api/v3/data/securitiesSummary", query, size=_SUMMARY_PAGE)
        by_day: dict[date, dict[str, Any]] = {}
        for item in rows:
            day = ref.day_of(_need(item, "tradingDate"), "tradingDate")
            if start <= day <= end:
                by_day[day] = item
        return ticker, [dict(by_day[d], _day=d) for d in sorted(by_day)], query

    def foreign_flow(self, symbol: str, start: date, end: date) -> Table:
        """Daily foreign buy/sell volume and value from ``securitiesSummary``
        (``totalForeignBuy``, ``totalForeignBuyValue``, ``totalForeignSell``,
        ``totalForeignSellValue``); ``net`` is computed as buy minus sell."""
        fetched = self._clock()
        ticker, items, query = self._summary(symbol, start, end)
        out = []
        for item in items:
            buy_v = _size(_need(item, "totalForeignBuy"), "totalForeignBuy")
            sell_v = _size(_need(item, "totalForeignSell"), "totalForeignSell")
            buy_x = _size(_need(item, "totalForeignBuyValue"), "totalForeignBuyValue")
            sell_x = _size(_need(item, "totalForeignSellValue"), "totalForeignSellValue")
            scale = self._value_scale
            out.append(
                {
                    "symbol": ticker,
                    "date": item["_day"],
                    "buy_volume": buy_v,
                    "buy_value": buy_x * scale,
                    "sell_volume": sell_v,
                    "sell_value": sell_x * scale,
                    "net_volume": buy_v - sell_v,
                    "net_value": (buy_x - sell_x) * scale,
                    "available_at": self._closed(item["_day"]),
                }
            )
        table = ref.build("vn_foreign_flow", flows.FOREIGN_FLOW_COLUMNS, out)
        ref.ensure(flows.check_flow(table), f"SSI foreign flow of {ticker}")
        return self._cite(table, "/api/v3/data/securitiesSummary", query, fetched)

    def foreign_room(self, symbol: str, start: date, end: date) -> Table:
        """Daily ``totalForeignRoom`` and ``remainForeignRoom`` (shares) from
        ``securitiesSummary``.  What ``totalForeignRoom`` counts is not defined in the docs
        [unverified]."""
        fetched = self._clock()
        ticker, items, query = self._summary(symbol, start, end)
        out = [
            {
                "symbol": ticker,
                "date": item["_day"],
                "room_total": _size(_need(item, "totalForeignRoom"), "totalForeignRoom"),
                "room_remaining": _size(_need(item, "remainForeignRoom"), "remainForeignRoom"),
                "available_at": self._closed(item["_day"]),
            }
            for item in items
        ]
        table = ref.build("vn_foreign_room", flows.FOREIGN_ROOM_COLUMNS, out)
        ref.ensure(flows.check_foreign_room(table), f"SSI foreign room of {ticker}")
        return self._cite(table, "/api/v3/data/securitiesSummary", query, fetched)

    def block_trades(self, symbol: str, start: date, end: date) -> Table:
        """Daily put-through totals (``totalDeal`` shares, ``totalDealValue``) from
        ``securitiesSummary``; days without put-through are skipped.  SSI returns no
        individual put-through trades, so ``granularity`` is ``"day"`` and ``price``/``ts`` are
        ``None``."""
        fetched = self._clock()
        ticker, items, query = self._summary(symbol, start, end)
        out = []
        for item in items:
            quantity = _size(_need(item, "totalDeal"), "totalDeal")
            if quantity == 0:
                continue
            out.append(
                {
                    "symbol": ticker,
                    "date": item["_day"],
                    "ts": None,
                    "board": "put-through",
                    "price": None,
                    "quantity": quantity,
                    "value": _size(_need(item, "totalDealValue"), "totalDealValue")
                    * self._value_scale,
                    "granularity": "day",
                    "available_at": self._closed(item["_day"]),
                }
            )
        table = ref.build("vn_block_trades", flows.BLOCK_COLUMNS, out)
        ref.ensure(flows.check_block_trades(table), f"SSI put-through totals of {ticker}")
        return self._cite(table, "/api/v3/data/securitiesSummary", query, fetched)

    def volume_profile(self, symbol: str, on: date, board: str = "G1") -> Table:
        raise ref.NotAvailable(
            "SSI Data documents no tick or trade-history endpoint, so no volume profile can be "
            "built; use DnseVnData.volume_profile or the 1m bars"
        )

    def _index_days(self, index: str, start: date, end: date) -> tuple[str, list[tuple[date, Any]]]:
        """``indexSummary`` rows per weekday of ``[start, end]`` (one call per weekday: the
        endpoint takes a single ``tradingDate``; holidays answer with an empty body)."""
        ref.window(start, end)
        name = index.strip().upper()
        if not _SYMBOL.fullmatch(name):
            raise ValueError(f"index must be letters and digits, got {index!r}")
        found: dict[date, Any] = {}
        day = start
        while day <= end:
            if day.weekday() < 5:
                query = {"index": name, "tradingDate": day.strftime("%Y/%m/%d")}
                for item in self._rows("/api/v3/data/indexSummary", query):
                    found[ref.day_of(_need(item, "tradingDate"), "tradingDate")] = item
            day += timedelta(days=1)
        return name, [(d, found[d]) for d in sorted(found) if start <= d <= end]

    def _index_table(
        self,
        index: str,
        start: date,
        end: date,
        fields: tuple[str, str, str, str],
        name: str,
        net: tuple[str, str] | None = None,
    ) -> tuple[Table, dict[str, Any], datetime]:
        """Flow table from ``indexSummary``; ``net`` names the API's own net volume and value
        fields, which must equal buy minus sell."""
        fetched = self._clock()
        label, items = self._index_days(index, start, end)
        buy_v, buy_x, sell_v, sell_x = fields
        scale = self._value_scale
        out = []
        mismatches = []
        for day, item in items:
            bv, bx = _size(_need(item, buy_v), buy_v), _size(_need(item, buy_x), buy_x)
            sv, sx = _size(_need(item, sell_v), sell_v), _size(_need(item, sell_x), sell_x)
            if net is not None:
                given_v = _size(_need(item, net[0]), net[0])
                given_x = _size(_need(item, net[1]), net[1])
                if given_v != bv - sv or given_x != bx - sx:
                    mismatches.append(
                        f"{label} {day}: {net[0]} {given_v} / {net[1]} {given_x} differ from "
                        f"buy - sell {bv - sv} / {bx - sx}"
                    )
            out.append(
                {
                    "index": label,
                    "date": day,
                    "buy_volume": bv,
                    "buy_value": bx * scale,
                    "sell_volume": sv,
                    "sell_value": sx * scale,
                    "net_volume": bv - sv,
                    "net_value": (bx - sx) * scale,
                    "available_at": self._closed(day),
                }
            )
        ref.ensure(mismatches, f"SSI {name} of {label}")
        table = ref.build(name, flows.PROP_FLOW_COLUMNS, out)
        ref.ensure(flows.check_flow(table), f"SSI {name} of {label}")
        return table, {"index": label, "from": start.isoformat(), "to": end.isoformat()}, fetched

    def proprietary_flow(self, index: str, start: date, end: date) -> Table:
        """Daily proprietary-desk buy/sell of ``index`` from ``indexSummary`` (``totalPropBuy``,
        ``totalPropBuyValue``, ``totalPropSell``, ``totalPropSellValue``).  Market level only:
        SSI documents no per-symbol proprietary flow.  Units of the volume fields are
        [unverified]."""
        table, params, fetched = self._index_table(
            index,
            start,
            end,
            ("totalPropBuy", "totalPropBuyValue", "totalPropSell", "totalPropSellValue"),
            "vn_proprietary_flow",
        )
        return self._cite(table, "/api/v3/data/indexSummary", params, fetched)

    def index_foreign_flow(self, index: str, start: date, end: date) -> Table:
        """Daily foreign buy/sell of the whole ``index`` from ``indexSummary``
        (``totalBuyForeign`` ...).  SSI also returns ``netPurchasesForeignVolume`` and
        ``netPurchasesForeignValue``: a row whose net differs from buy minus sell is refused."""
        table, params, fetched = self._index_table(
            index,
            start,
            end,
            (
                "totalBuyForeign",
                "totalBuyForeignValue",
                "totalSellForeign",
                "totalSellForeignValue",
            ),
            "vn_index_foreign_flow",
            net=("netPurchasesForeignVolume", "netPurchasesForeignValue"),
        )
        return self._cite(table, "/api/v3/data/indexSummary", params, fetched)


# --------------------------------------------------------------------------- trading


def build_order(
    order: OrderRequest,
    *,
    account_no: str,
    device_id: str,
    derivative: bool = False,
    market_orders: Mapping[str, str] = MARKET_ORDER,
    user_agent: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """``(venue, POST /api/v3/trading/order body)``; ``ValueError`` names the offending field.

    The body follows the SDK's ``PlaceOrderRequest``: ``side`` B/S, integer ``quantity``, string
    ``price`` (VND; ``"0"`` for every type but LO) and the caller's ``client_order_id`` as
    ``clientRequestId`` (at most 20 characters).  PLO is sent with ``"0"`` as the server's error
    table asks ("400116: The order price must be = 0 for ATO, ATC, MTL, MAK, MOK, and PLO order
    types"; the SDK wants a price for PLO).  Stock prices must be whole VND: a price like
    ``45.5`` is a thousands-of-VND value and is refused.  SSI orders have no time in force: only
    ``"day"`` is accepted.
    """
    venue, ticker = split_instrument(order.instrument)
    if venue not in ORDER_TYPES:
        raise ValueError(f"instrument venue {venue!r} is not an SSI venue {list(VENUES)}")
    if derivative != (venue == "HNXDS"):
        kind = "derivative" if derivative else "equity"
        raise ValueError(f"venue {venue} cannot be traded on this {kind} account")
    if not 1 <= len(order.client_order_id) <= MAX_CLIENT_ID:
        raise ValueError(
            f"client_order_id must be 1-{MAX_CLIENT_ID} characters (SSI clientRequestId)"
        )
    if order.time_in_force != "day":
        raise ValueError(
            f"time_in_force must be 'day' (SSI has no other), got {order.time_in_force!r}"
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
            f"SSI lists {sorted(ORDER_TYPES[venue])}"
        )
    if kind == "LO":
        if order.price is None or order.price <= 0:
            raise ValueError(f"{kind} orders need a positive price")
        if not derivative and order.price != order.price.to_integral_value():
            raise ValueError(f"stock prices are whole VND (not thousands), got {order.price}")
        price = g.plain(order.price)
    else:
        if order.price is not None:
            raise ValueError(f"{kind} orders take no price")
        price = "0"
    body: dict[str, Any] = {
        "accountNo": account_no,
        "symbol": ticker.upper(),
        "side": "B" if order.side is Side.BUY else "S",
        "quantity": int(quantity),
        "price": price,
        "orderType": kind,
        "clientRequestId": order.client_order_id,
        "deviceId": device_id,
        "userAgent": user_agent or "vietquant",
    }
    if derivative:
        body["isReturnOrderId"] = True  # derivative accounts otherwise get no orderId back
    return venue, body


_STATES = {
    "PD": OrderState.SUBMITTED,
    "WA": OrderState.SUBMITTED,
    "RS": OrderState.SUBMITTED,
    "SD": OrderState.SUBMITTED,
    "IAV": OrderState.SUBMITTED,
    "QU": OrderState.ACCEPTED,
    "PF": OrderState.PARTIALLY_FILLED,
    "FF": OrderState.FILLED,
    "FFPC": OrderState.CANCELED,
    "CL": OrderState.CANCELED,
    "RJ": OrderState.REJECTED,
    "EX": OrderState.EXPIRED,
}
_PENDING = {"WM": "pending_modify", "WC": "pending_cancel"}


def order_event(
    payload: Mapping[str, Any], *, instrument: str, ts_init: int, status: object = None
) -> Event:
    """Map an ``orderEvent`` (or a REST order row) to an ``OrderEvent``.

    ``WM``/``WC`` (waiting modify/cancel) keep the order live; ``FFPC`` (filled partly, rest
    cancelled) is terminal ``CANCELED`` with the filled volume.  Unknown codes become a warning
    ``LogEvent``.
    """
    code = str(status if status is not None else _need(payload, "orderStatus")).upper()
    filled = _size(payload.get("filledQty") or 0, "filledQty")
    reason = ""
    if code in _PENDING:
        state = OrderState.PARTIALLY_FILLED if filled > 0 else OrderState.ACCEPTED
        reason = _PENDING[code]
    elif code in _STATES:
        state = _STATES[code]
    else:
        return _log("warning", f"unmapped SSI order status {code!r}", ts_init)
    stamp = payload.get("modifiedTime") or payload.get("inputTime")
    return OrderEvent(
        ts_event=_ns(ssi_time(stamp, "modifiedTime")) if stamp else ts_init,
        ts_init=ts_init,
        client_order_id=str(_need(payload, "clientRequestId")),
        instrument=instrument,
        state=state,
        side=Side.BUY if payload.get("side") == "B" else Side.SELL,
        quantity=_size(_need(payload, "quantity"), "quantity"),
        order_type=str(payload.get("orderType") or ""),
        price=_opt_price(payload.get("price")),
        filled=filled,
        venue_order_id=str(payload.get("orderId") or ""),
        reason=reason
        or str(
            payload.get("rejectReason")
            or payload.get("errorMessage")
            or payload.get("message")
            or ""
        ),
    )


def _error_code(body: object) -> int | None:
    """The numeric ``code`` of an SSI error body (``{"code", "msg"}``; JSON text or parsed)."""
    if isinstance(body, str | bytes):
        try:
            body = json.loads(body)
        except ValueError:
            return None
    if not isinstance(body, Mapping):
        return None
    try:
        return int(str(body.get("code")))
    except ValueError:
        return None


def _opt_price(value: object) -> Decimal | None:
    """The order price in VND, or ``None`` for market-priced orders (``"0"``, ``"ATO"``, ...)."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        number = _number(value, "price")
    except AdapterError:
        return None  # a word such as "ATO" or "MP"
    return _tidy(number) if number > 0 else None


def fill_event(payload: Mapping[str, Any], *, instrument: str, ts_init: int) -> FillEvent:
    """Map an ``orderMatchEvent`` to a ``FillEvent`` (price and quantity as reported).

    ``trade_id`` is ``<orderId>:<notifyId>``: the match event carries no match id, and
    ``notifyId`` is the "Serial number of the event message".  A match without a ``notifyId``,
    or with ``0`` (which the SDK accepts and V2 resets to every day), gets an empty one: two such
    matches of an order could not be told from one repeated report, so the runtime quarantines
    it instead of booking it."""
    notify = payload.get("notifyId")
    missing = notify is None or str(notify).strip() in ("", "0")
    trade_id = "" if missing else f"{payload.get('orderId', '')}:{notify}"
    return FillEvent(
        ts_event=_ns(ssi_time(_need(payload, "matchTime"), "matchTime")),
        ts_init=ts_init,
        client_order_id=str(_need(payload, "clientRequestId")),
        instrument=instrument,
        side=Side.BUY if payload.get("side") == "B" else Side.SELL,
        price=_price(_need(payload, "matchPrice"), 1, "matchPrice"),
        quantity=_size(_need(payload, "matchQty"), "matchQty"),
        trade_id=trade_id,
    )


def portfolio_event(payload: Mapping[str, Any], *, instrument: str, ts_init: int) -> PositionEvent:
    """Map a derivative ``clientPortfolioEvent`` (or REST open position) to a ``PositionEvent``."""
    net = _size(payload.get("net") or 0, "net")
    average = payload.get("bidAvgPrice") if net > 0 else payload.get("askAvgPrice")
    return PositionEvent(
        ts_event=ts_init,
        ts_init=ts_init,
        instrument=instrument,
        quantity=net,
        average_price=_tidy(_number(average or 0, "avgPrice")) if net else Decimal(0),
        settled=net,
        realized_pnl=_tidy(_number(payload.get("tradingPL") or 0, "tradingPL")),
    )


def _equity_position(row: Mapping[str, Any], *, instrument: str, ts_init: int) -> PositionEvent:
    quantity = _size(_need(row, "quantity"), "quantity")
    return PositionEvent(
        ts_event=ts_init,
        ts_init=ts_init,
        instrument=instrument,
        quantity=quantity,
        average_price=_tidy(_number(row.get("costPrice") or 0, "costPrice")),
        settled=_size(row.get("sellableQuantity") or 0, "sellableQuantity"),
    )


class SsiBroker:
    """SSI trading over REST (signed orders) and the WebSocket stream (order/portfolio events).

    The account number comes from ``account_no`` or ``SSI_ACCOUNT``; its type (CASH, MARGIN,
    DERIVATIVE) is read from ``/api/v3/account/info`` by :meth:`connect`.  Trading rights need an
    OTP: pass it to :meth:`connect` (or set ``SSI_OTP``), or for Smart OTP call
    :meth:`request_otp`, approve in iBoard and pass the transaction id.

    A send refused with HTTP 400 or 422, or with HTTP 409 and code 409102/409103 (buying power,
    balance), is ``REJECTED``; any other 409 (409100: the clientRequestId was used today), a
    5xx, a timeout or a lost reply is an unknown outcome, which :meth:`order_status` can resolve
    from the day's order book.  Conditional-order events (``fcoEvent``, documented as
    ``{"type": "fcoEvent", "data": {...}}``, flat ``data.eventType`` in the SDK) are logged once
    per conditional order and never become orders.
    """

    info = ProviderInfo(
        name="ssi-trading",
        title="SSI FastConnect V3 trading (orders, positions, events)",
        markets=("vn.hose", "vn.hnx", "vn.upcom", "vn.vn30f"),
        data=False,
        streaming=True,
        trading=True,
        paper_trading=False,
        requires_key=True,
        free_tier="SSI account with FastConnect enabled; the UAT environment is announced by SSI",
        terms_url="https://developers.ssi.com.vn/docs/getting-started/terms-and-environments",
        docs_url="https://developers.ssi.com.vn/docs/api-reference/trade-order-place",
        env=(KEY_ENV, SECRET_ENV, PRIVATE_KEY_ENV, ACCOUNT_ENV, OTP_ENV),
        extras=("live",),
        verified="",
        time_in_force=("day",),
        limit_only=tuple(sorted(set(ORDER_TYPES) - set(MARKET_ORDER))),
        notes=(
            "orders are real: SSI documents no paper environment (UAT 'to be announced')",
            "X-Signature = RSA PKCS#1 v1.5 SHA-256 hex of the exact JSON body, pure stdlib",
            "order types: HOSE LO/ATO/ATC/MTL/MP, HNX LO/ATC/MP/MTL/MOK/MAK/PLO, UPCoM LO "
            "(SSI does not tabulate it per board: derived from its docs and SDK, exchange rules)",
            "generic 'market' maps to MTL on HOSE, HNX and VN30F (MTL is also accepted on VN30F); "
            "only time_in_force 'day'; every type but LO is sent with price '0', PLO included",
            "client_order_id <= 20 chars is sent as clientRequestId, so cancel()/amend() work for "
            "orders of earlier sessions; never resend a timed-out order under a new id",
            "trading prices are VND; stock prices must be whole VND (thousands are refused)",
            "fees are 0; position realized_pnl is 0 for stocks (derivative tradingPL is used)",
            "account(): equity=totalEquity, buying_power=purchasingPower (cash/margin) or eeSSI "
            "(derivative), cash=accountBalance, margin_used=totalDebt or marginReqSSI",
        ),
    )

    def __init__(
        self,
        account_no: str | None = None,
        *,
        api_url: str = API_URL,
        stream_url: str = STREAM_URL,
        device_id: str | None = None,
        user_agent: str | None = None,
        market_orders: Mapping[str, str] = MARKET_ORDER,
        max_reconnects: int | None = None,
    ) -> None:
        self._account = account_no
        self._trading = _Api(api_url, _Session(api_url, trading=True))
        self._data = _Api(api_url, _Session(api_url, trading=False))
        self._stream_url = stream_url
        self._device = device_id
        self._user_agent = user_agent
        self._market_orders = dict(market_orders)
        self._max_reconnects = max_reconnects
        self._pump = g.EventPump()
        self._account_type: str | None = None
        self._known: dict[str, str] = {}  # client id -> instrument
        # (year, month) of a futures contract -> the one instrument this broker reports it as
        self._futures: dict[tuple[int, int], str] = {}
        self._venues: dict[str, str] = {}
        self._logged: set[str] = set()  # conditional orders and event types already logged

    # -- configuration -----------------------------------------------------------------

    def _account_no(self) -> str:
        return self._account or credential(ACCOUNT_ENV) or ""

    def _device_id(self) -> str:
        if self._device:
            return self._device
        configured = credential(DEVICE_ENV, required=False)
        if configured:
            return configured
        return "vq-" + hashlib.sha256(str(uuid.getnode()).encode()).hexdigest()[:24]

    @property
    def _derivative(self) -> bool:
        if self._account_type is not None:
            return self._account_type == "DERIVATIVE"
        return self._account_no().endswith("8")  # SSI: ...8 = derivative account

    def _signed(self, method: str, path: str, body: Mapping[str, Any]) -> Any:
        key = credential(PRIVATE_KEY_ENV)
        assert key is not None
        content = json.dumps(dict(body)).encode()  # the exact bytes that are signed and sent
        return self._trading.call(
            method, path, body=content, extra={"X-Signature": sign_body(content, key)}
        )

    # -- Broker protocol ---------------------------------------------------------------

    def request_otp(self) -> str:
        """Request an OTP (SMS/email) or Smart OTP push; returns the ``transactionId``."""
        return self._trading.session.request_otp()

    async def connect(self, otp: str | None = None, transaction_id: str | None = None) -> None:
        """Authenticate for trading (``otp``/``transaction_id``/``SSI_OTP``), load the account."""
        code = otp or (None if transaction_id else credential(OTP_ENV))
        await asyncio.to_thread(self._trading.session.authenticate, code, transaction_id)
        accounts = await asyncio.to_thread(self._trading.call, "GET", "/api/v3/account/info")
        rows = accounts.get("data", accounts) if isinstance(accounts, dict) else accounts
        mine = next((a for a in rows or [] if str(a.get("accountNo")) == self._account_no()), None)
        if mine is None:
            raise AdapterError("the SSI account number is not among the accounts of this API key")
        self._account_type = str(mine.get("accountType", ""))

    def expect_instruments(self, instruments: Sequence[str]) -> None:
        """The instruments the node trades (the node calls this before the first
        ``positions``): a futures contract is reported under the code named here, old or KRX,
        whichever code SSI uses."""
        for instrument in instruments:
            venue, ticker = split_instrument(instrument)
            if venue == "HNXDS":
                self._future(ticker)

    async def submit(self, order: OrderRequest) -> None:
        venue, body = build_order(
            order,
            account_no=self._account_no(),
            device_id=self._device_id(),
            derivative=self._derivative,
            market_orders=self._market_orders,
            user_agent=self._user_agent,
        )
        if venue == "HNXDS":
            self._future(body["symbol"])  # names the contract, unless it already has a name
        # a missing/invalid key raises MissingCredentials in _signed, before any request
        try:
            placed = await asyncio.to_thread(self._signed, "POST", "/api/v3/trading/order", body)
        except AdapterError as exc:
            status, detail = g.http_failure(exc)
            refused = status in (400, 422) or (
                status == 409 and _error_code(detail) in _REFUSED_409
            )
            if not refused:
                if g.ambiguous_submit(exc, status):
                    self._known.setdefault(order.client_order_id, order.instrument)
                    raise UnknownOutcome(str(exc)) from None
                raise
            self._refuse(order, body["orderType"], g.json_message(detail))
            return
        reply = placed.get("data", placed) if isinstance(placed, dict) else None
        if not isinstance(reply, dict) or not (reply.get("orderId") or reply.get("orderStatus")):
            # a 2xx body with an error code ({"code", "msg"}, which the SDK reads as an error)
            # and no order: a plain refusal as above; anything else cannot prove there is none
            if isinstance(placed, Mapping):
                err = _error_code(placed)
                status = None if err is None else err // 1000 if err >= 1000 else err
                if err is not None and (status in (400, 422) or err in _REFUSED_409):
                    reason = str(placed.get("msg") or placed.get("message") or err)
                    self._refuse(order, body["orderType"], reason)
                    return
            self._known[order.client_order_id] = order.instrument
            raise UnknownOutcome("SSI submit reply lacks an order id and status")
        self._known[order.client_order_id] = order.instrument
        code = str(reply.get("orderStatus") or "PD").upper()
        now = g.now_ns()
        self._pump.put(
            OrderEvent(
                ts_event=now,
                ts_init=now,
                client_order_id=order.client_order_id,
                instrument=order.instrument,
                state=_STATES.get(code, OrderState.SUBMITTED),
                side=order.side,
                quantity=order.quantity,
                order_type=body["orderType"],
                price=order.price,
                venue_order_id=str(reply.get("orderId") or ""),
            )
        )

    def _refuse(self, order: OrderRequest, order_type: str, reason: str) -> None:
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
                order_type=order_type,
                price=order.price,
                reason=reason,
            )
        )

    async def order_status(self, order: OrderRequest) -> OrderEvent | None:
        """SSI's report of ``order`` from today's order book (``GET /api/v3/trading/orderBook``,
        rows matched by ``clientRequestId``), or ``None`` when the book does not list it, which
        does not prove that SSI refused it.  What the runtime asks after a submit whose outcome
        is unknown.  ``from``/``to`` are today's date as ``YYYY/MM/DD`` (the SDK's form; the
        portal shows ISO 8601), and pages are read until one comes back empty (the SDK: do not
        trust ``totalRecord``), at most ``BOOK_PAGES``."""
        day = datetime.now(_ICT).strftime("%Y/%m/%d")
        for page in range(1, BOOK_PAGES + 1):
            reply = await asyncio.to_thread(
                self._trading.call,
                "GET",
                "/api/v3/trading/orderBook",
                query={
                    "accountNo": self._account_no(),
                    "from": day,
                    "to": day,
                    "pageIndex": page,
                    "pageSize": BOOK_PAGE_SIZE,
                },
            )
            data = reply.get("data", reply) if isinstance(reply, dict) else None
            rows = data.get("orderList") if isinstance(data, Mapping) else None
            if not rows:
                return None
            for row in rows:
                if str(row.get("clientRequestId")) != order.client_order_id:
                    continue
                found = {**row, "side": row.get("side") or row.get("buySell")}  # SDK: buySell
                event = order_event(found, instrument=order.instrument, ts_init=g.now_ns())
                if isinstance(event, OrderEvent):
                    return event
                raise AdapterError(
                    f"SSI order book: order {order.client_order_id} has the unmapped status "
                    f"{row.get('orderStatus')!r}"
                )
        return None

    async def cancel(self, client_order_id: str) -> None:
        body = {
            "accountNo": self._account_no(),
            "clientRequestId": client_order_id,
            "clientCancelId": uuid.uuid4().hex[:MAX_CLIENT_ID],
            "deviceId": self._device_id(),
            "userAgent": self._user_agent or "vietquant",
        }
        await asyncio.to_thread(self._signed, "DELETE", "/api/v3/trading/order", body)

    async def amend(
        self,
        client_order_id: str,
        *,
        price: Decimal | None = None,
        quantity: Decimal | None = None,
    ) -> None:
        """Modify a live order: exactly one of ``price`` (VND) or ``quantity`` per request."""
        if (price is None) == (quantity is None):
            raise ValueError("pass exactly one of price or quantity (SSI refuses both at once)")
        body: dict[str, Any] = {
            "accountNo": self._account_no(),
            "clientRequestId": client_order_id,
            "clientModifyId": uuid.uuid4().hex[:MAX_CLIENT_ID],
            "deviceId": self._device_id(),
            "userAgent": self._user_agent or "vietquant",
        }
        if price is not None:
            if price <= 0:
                raise ValueError("price must be positive")
            if not self._derivative and price != price.to_integral_value():
                raise ValueError(f"stock prices are whole VND (not thousands), got {price}")
            body["price"] = g.plain(price)
        if quantity is not None:
            if quantity <= 0 or quantity != quantity.to_integral_value():
                raise ValueError(f"quantity must be a positive whole number, got {quantity}")
            body["quantity"] = int(quantity)
        await asyncio.to_thread(self._signed, "PUT", "/api/v3/trading/order", body)

    async def account(self) -> AccountEvent:
        account = self._account_no()
        balance = await asyncio.to_thread(
            self._trading.call,
            "GET",
            "/api/v3/trading/accountBalance",
            query={"accountNo": account},
        )
        power = await asyncio.to_thread(
            self._trading.call, "GET", "/api/v3/trading/ppmmrAccount", query={"accountNo": account}
        )
        balance = balance.get("data", balance) if isinstance(balance, dict) else {}
        power = power.get("data", power) if isinstance(power, dict) else {}
        now = g.now_ns()
        if self._derivative:
            bal, pw = _need(balance, "derivative"), _need(power, "derivative")
            return AccountEvent(
                ts_event=now,
                ts_init=now,
                currency="VND",
                cash=_size(_need(bal, "accountBalance"), "accountBalance"),
                equity=_size(_need(pw, "totalEquity"), "totalEquity"),
                buying_power=_size(_need(pw, "eeSSI"), "eeSSI"),
                margin_used=_size(pw.get("marginReqSSI") or 0, "marginReqSSI"),
            )
        bal, pw = _need(balance, "equity"), _need(power, "equity")
        return AccountEvent(
            ts_event=now,
            ts_init=now,
            currency="VND",
            cash=_size(_need(bal, "accountBalance"), "accountBalance"),
            equity=_size(_need(pw, "totalEquity"), "totalEquity"),
            buying_power=_size(_need(pw, "purchasingPower"), "purchasingPower"),
            margin_used=_size(bal.get("totalDebt") or 0, "totalDebt"),
        )

    def _venue_of_symbol(self, symbol: str) -> str:
        """The market a stock trades on, from the boards SSI lists it on.  A market that takes no
        orders today (HNX shares moved to HOSE) does not decide while another board lists the
        stock too, and is asked about again: the listing moves.  A stock listed on two markets
        that both trade is refused: the market cannot be told."""
        if self._derivative:
            return "HNXDS"
        now = g.now_ns()
        known = self._venues.get(symbol)
        if known is not None and ref.takes_orders(known, now):
            return known
        reply = self._data.call("GET", "/api/v3/data/securitiesByBoard", query={"symbol": symbol})
        rows = reply.get("data", reply) if isinstance(reply, dict) else reply
        venues = set()
        for row in rows or [{}]:
            board = str(_need(row, "board")).upper()
            venue = _BOARD_VENUES.get(board)
            if venue not in ref.EXCHANGES:
                raise AdapterError(f"unknown SSI board {board!r} for {symbol}")
            venues.add(venue)
        markets = sorted(v for v in venues if ref.takes_orders(v, now)) or sorted(venues)
        if len(markets) != 1:
            raise AdapterError(f"SSI lists {symbol} on {markets}: cannot tell where it trades")
        self._venues[symbol] = markets[0]
        return markets[0]

    async def positions(self) -> list[PositionEvent]:
        reply = await asyncio.to_thread(
            self._trading.call,
            "GET",
            "/api/v3/trading/position",
            query={"accountNo": self._account_no()},
        )
        data = reply.get("data", reply) if isinstance(reply, dict) else {}
        now = g.now_ns()
        out: list[PositionEvent] = []
        for row in data.get("equity") or []:
            symbol = str(_need(row, "symbol"))
            venue = await asyncio.to_thread(self._venue_of_symbol, symbol)
            out.append(_equity_position(row, instrument=instrument_id(venue, symbol), ts_init=now))
        derivative = data.get("derivative") or {}
        for row in derivative.get("derOpenPositions") or []:
            instrument = self._future(str(_need(row, "symbol")))
            out.append(portfolio_event(row, instrument=instrument, ts_init=now))
        return out

    def _future(self, symbol: str) -> str:
        """The instrument of a futures code.  The first name a contract gets (by the node's
        instruments, an order or a report) stays for the run: a change would move a position
        between instruments."""
        instrument = instrument_id("HNXDS", symbol)
        key = _contract(symbol)
        return instrument if key is None else self._futures.setdefault(key, instrument)

    async def _updates(self) -> AsyncIterator[Event]:
        account = self._account_no()
        topics = [f"order.{account}"] + ([f"portfolio.{account}"] if self._derivative else [])
        session = self._trading.session
        async for item in frames(
            self._stream_url,
            session.token,
            subscribe_frames("TRADING", topics),
            max_reconnects=self._max_reconnects,
        ):
            now = g.now_ns()
            if item is RECONNECTED:
                yield _log(
                    "warning", "ssi trading stream reconnected; reconcile orders and positions", now
                )
                continue
            for event in await self._map_update(item, now):
                yield event

    async def _map_update(self, frame: Mapping[str, Any], now: int) -> list[Event]:
        data = frame.get("data")
        if not isinstance(data, Mapping):
            return []
        if frame.get("type") == "fcoEvent" or data.get("eventType") == "fcoEvent":
            return self._conditional_order(data, now)
        kind = data.get("eventType")
        if kind not in ("orderEvent", "orderMatchEvent", "clientPortfolioEvent"):
            raw = kind if kind is not None else frame.get("type")
            if f"kind:{raw}" in self._logged:
                return []
            self._logged.add(f"kind:{raw}")
            return [_log("warning", f"unrecognised SSI trading event {raw!r}: ignored", now)]
        symbol = str(_need(data, "symbol"))
        if kind == "clientPortfolioEvent":
            return [portfolio_event(data, instrument=self._future(symbol), ts_init=now)]
        client_id = str(_need(data, "clientRequestId"))
        instrument = self._known.get(client_id)
        if instrument is None:
            venue = await asyncio.to_thread(self._venue_of_symbol, symbol)
            instrument = self._future(symbol) if venue == "HNXDS" else instrument_id(venue, symbol)
        if kind == "orderMatchEvent":
            return [fill_event(data, instrument=instrument, ts_init=now)]
        return [order_event(data, instrument=instrument, ts_init=now)]

    def _conditional_order(self, data: Mapping[str, Any], now: int) -> list[Event]:
        """A conditional-order (FCO) event: logged once per ``fcoId``, never an order."""
        fco = str(data.get("fcoId") or "")
        if f"fco:{fco}" in self._logged:
            return []
        self._logged.add(f"fco:{fco}")
        symbol = data.get("instrumentID", data.get("symbol"))  # portal: instrumentID; SDK: symbol
        text = (
            f"SSI conditional order {fco} ({symbol}, {data.get('processStatus')}) is not traded "
            "or tracked by this adapter; an order it places is reported on its own"
        )
        return [_log("warning", text, now)]

    async def events(self) -> AsyncIterator[Event]:
        self._pump.start(self._updates)
        async for event in self._pump.iterate():
            yield event

    async def close(self) -> None:
        await self._pump.close()
