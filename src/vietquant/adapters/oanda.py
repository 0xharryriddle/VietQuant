"""OANDA v20 practice (fxTrade Practice): FX candles, pricing stream and practice broker.

Hosts: REST ``api-fxpractice.oanda.com``, streams ``stream-fxpractice.oanda.com`` (both
practice only; the broker refuses other hosts).  Authentication is ``Authorization: Bearer
<OANDA_PRACTICE_TOKEN>``; streaming endpoints need ``OANDA_PRACTICE_ACCOUNT_ID`` too.

Streams are HTTP responses of newline-delimited JSON with ``Transfer-Encoding: chunked`` (not
WebSockets).  They are read with stdlib ``http.client`` in a daemon thread that hands lines to
the event loop (:func:`stream_lines`); a dead connection (no line, including heartbeats, for
30 s) or a clean close reconnects with capped exponential backoff and emits a warning
``LogEvent``.  Closing the consumer stops the thread by shutting the socket down.

Candles: ``/v3/instruments/{instrument}/candles`` (mid prices by default).  OANDA stamps a
candle with its *start*; ``ts`` is start + granularity and only ``complete`` candles are
returned.  ``volume`` is OANDA's tick count, not traded units.  A request is split into windows
below OANDA's 5000-candle cap.

Broker mapping: ``market`` -> MARKET (OANDA allows only FOK/IOC, so ``day``/``gtc`` mean its
default FOK), ``limit`` -> LIMIT (``day``->GFD, ``gtc``->GTC, ``ioc``, ``fok``); units are
signed (sell negative); the client order id is stored as ``clientExtensions.id`` (<=128
chars) and orders are cancelled through the ``@client-id`` specifier.  Netting accounts only:
an open position with both long and short units raises.  Events come from the transactions
stream (MARKET_ORDER/LIMIT_ORDER, ORDER_FILL, ORDER_CANCEL, *_ORDER_REJECT).
"""

from __future__ import annotations

import asyncio
import http.client
import ssl
import threading
import urllib.parse
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Any
from zoneinfo import ZoneInfo

from vietquant.adapters import _global as g
from vietquant.adapters._http import USER_AGENT, RateLimiter, request
from vietquant.adapters._ws import RECONNECTED
from vietquant.adapters.base import (
    AdapterError,
    OrderRequest,
    ProviderInfo,
    RestoredOrder,
    UnknownOutcome,
    credential,
)
from vietquant.core.domain import Side
from vietquant.runtime.events import (
    AccountEvent,
    Event,
    FillEvent,
    InstrumentStatus,
    LogEvent,
    OrderEvent,
    OrderState,
    PositionEvent,
    QuoteTick,
    StatusEvent,
    instrument_id,
    split_instrument,
)
from vietquant.tables import Table

TOKEN_ENV = "OANDA_PRACTICE_TOKEN"
ACCOUNT_ENV = "OANDA_PRACTICE_ACCOUNT_ID"
VENUE = "OANDA"
_NEW_YORK = ZoneInfo("America/New_York")
REST_URL = "https://api-fxpractice.oanda.com"
STREAM_URL = "https://stream-fxpractice.oanda.com"
_GRANULARITY = {
    "1m": "M1",
    "5m": "M5",
    "15m": "M15",
    "30m": "M30",
    "1h": "H1",
    "4h": "H4",
    "1d": "D",
    "1w": "W",
}
_PRICE_KEYS = {"M": "mid", "B": "bid", "A": "ask"}
_MAX_CANDLES = 4000  # per request; OANDA's cap is 5000
_REJECTIONS = {400, 403, 404}
_READ_TIMEOUT = 30.0  # heartbeats arrive every ~5 s

_INFO_COMMON = {
    "markets": ("fx.spot",),
    "requires_key": True,
    "terms_url": "https://www.oanda.com/legal/",
    "docs_url": "https://developer.oanda.com/rest-live-v20/introduction/",
    "env": (TOKEN_ENV, ACCOUNT_ENV),
}


def _instrument(symbol: str) -> str:
    bare = g.strip_venue(symbol, VENUE).upper().replace("/", "_")
    base, sep, quote_ccy = bare.partition("_")
    if not sep or not base.isalnum() or not quote_ccy.isalnum():
        raise ValueError(f"OANDA instrument must look like EUR_USD, got {symbol!r}")
    return bare


def auth_headers() -> dict[str, str]:
    """Bearer header from ``OANDA_PRACTICE_TOKEN`` (raises ``MissingCredentials``)."""
    token = credential(TOKEN_ENV)
    assert token is not None
    return {"Authorization": f"Bearer {token}"}


def _account_id() -> str:
    account = credential(ACCOUNT_ENV)
    assert account is not None
    return urllib.parse.quote(account, safe="")


def parse_candles(
    payload: dict[str, Any], seconds: int, price: str = "M"
) -> list[tuple[datetime, Decimal, Decimal, Decimal, Decimal, Decimal]]:
    """Complete candles of a v20 candles response as ``(close, o, h, l, c, volume)`` rows."""
    key = _PRICE_KEYS[price]
    rows = []
    for candle in payload.get("candles", []):
        if not candle.get("complete"):
            continue  # the forming candle is not yet knowable
        quote = candle.get(key)
        if not isinstance(quote, dict):
            raise AdapterError(f"OANDA candle lacks the {key!r} price block")
        close = g.ns_to_datetime(g.rfc3339_ns(candle["time"], "time") + seconds * 1_000_000_000)
        o, h, low, c = (g.dec(quote[k], k) for k in ("o", "h", "l", "c"))
        rows.append((close, o, h, low, c, g.dec(candle.get("volume", 0), "volume")))
    return rows


def pricing_events(
    message: dict[str, Any], ts_init: int, tradeable: dict[str, tuple[bool, date]]
) -> list[Event]:
    """Map a pricing-stream line to ``QuoteTick`` and, when tradeability flips or a new day
    starts (in New York, OANDA's day), ``StatusEvent``: a status holds for its day only.

    ``tradeable`` is the per-instrument state carried between calls.
    """
    if message.get("type") != "PRICE":
        return []  # HEARTBEAT
    symbol = str(message["instrument"])
    instrument = instrument_id(VENUE, symbol)
    ts_event = g.rfc3339_ns(message["time"], "time")
    bids, asks = message.get("bids") or [], message.get("asks") or []
    out: list[Event] = []
    flag = bool(message.get("tradeable"))
    day = g.ns_to_datetime(ts_event).astimezone(_NEW_YORK).date()
    if tradeable.get(symbol) != (flag, day):
        tradeable[symbol] = (flag, day)
        out.append(
            StatusEvent(
                ts_event=ts_event,
                ts_init=ts_init,
                instrument=instrument,
                status=InstrumentStatus.TRADING if flag else InstrumentStatus.HALTED,
                detail=str(message.get("status", "")),
            )
        )
    out.append(
        QuoteTick(
            ts_event=ts_event,
            ts_init=ts_init,
            instrument=instrument,
            bid=g.dec(bids[0]["price"], "bid") if bids else None,
            bid_size=g.dec(bids[0].get("liquidity", 0), "liquidity") if bids else Decimal(0),
            ask=g.dec(asks[0]["price"], "ask") if asks else None,
            ask_size=g.dec(asks[0].get("liquidity", 0), "liquidity") if asks else Decimal(0),
        )
    )
    return out


async def stream_lines(
    url: str, headers: dict[str, str], *, read_timeout: float = _READ_TIMEOUT
) -> AsyncIterator[bytes]:
    """Yield the lines of one chunked HTTP streaming response until it ends or fails.

    A daemon thread owns the blocking ``http.client`` connection; ``AdapterError`` is raised
    for HTTP errors, timeouts and broken connections.  Leaving the generator closes the socket.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[object] = asyncio.Queue()
    stop = threading.Event()
    conn_box: list[http.client.HTTPConnection] = []
    end = object()
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("https", "http"):
        raise AdapterError(f"stream URL must be http(s), got {parts.scheme!r}")
    target = parts.path + (f"?{parts.query}" if parts.query else "")
    where = f"{parts.scheme}://{parts.netloc}{parts.path}"

    def post(item: object) -> None:
        try:
            loop.call_soon_threadsafe(queue.put_nowait, item)
        except RuntimeError:  # loop closed while shutting down
            stop.set()

    def work() -> None:
        try:
            if parts.scheme == "https":
                conn: http.client.HTTPConnection = http.client.HTTPSConnection(
                    parts.netloc, timeout=read_timeout, context=ssl.create_default_context()
                )
            else:  # plain http exists for local test servers; OANDA itself is https only
                conn = http.client.HTTPConnection(parts.netloc, timeout=read_timeout)
            conn_box.append(conn)
            conn.request("GET", target, headers={"User-Agent": USER_AGENT, **headers})
            response = conn.getresponse()
            if response.status != 200:
                detail = response.read(500).decode("utf-8", "replace")
                raise AdapterError(f"GET {where} failed with HTTP {response.status}: {detail}")
            while not stop.is_set():
                line = response.readline()
                if not line:
                    break
                post(line)
            post(end)
        except AdapterError as exc:
            post(exc)
        except (OSError, http.client.HTTPException) as exc:
            if not stop.is_set():
                post(AdapterError(f"GET {where} stream failed: {exc}"))
        except ValueError as exc:  # "Invalid header value b'Bearer <token>'" quotes the secret
            post(
                AdapterError(f"GET {where} stream failed: malformed request ({type(exc).__name__})")
            )
        finally:
            if conn_box:
                conn_box[0].close()

    threading.Thread(target=work, name="oanda-stream", daemon=True).start()
    try:
        while True:
            item = await queue.get()
            if item is end:
                return
            if isinstance(item, BaseException):
                raise item
            yield item  # type: ignore[misc]
    finally:
        stop.set()
        if conn_box and conn_box[0].sock is not None:
            try:
                conn_box[0].sock.shutdown(2)
            except OSError:
                pass


async def reconnecting_lines(
    url: str, headers: dict[str, str], *, max_reconnects: int | None = None
) -> AsyncIterator[object]:
    """:func:`stream_lines` with reconnects; yields decoded JSON objects and ``RECONNECTED``."""
    attempt, reconnecting = 0, False
    while True:
        failure: AdapterError | None = None
        try:
            async for line in stream_lines(url, headers):
                attempt = 0
                if reconnecting:
                    reconnecting = False
                    yield RECONNECTED
                text = line.strip()
                if text:
                    yield g.loads(text)
        except AdapterError as exc:
            status, _ = g.http_failure(exc)
            if status is not None and status < 500 and status != 429:
                raise  # bad token / account / instrument: retrying cannot help
            failure = exc
        attempt += 1
        if max_reconnects is not None and attempt > max_reconnects:
            raise failure or AdapterError(f"stream {url.split('?')[0]} closed by the server")
        reconnecting = True
        await asyncio.sleep(min(30.0, 0.5 * 2 ** min(attempt, 10)))


class OandaData:
    """OANDA practice market data: candles and the pricing stream (quotes, status)."""

    info = ProviderInfo(
        name="oanda",
        title="OANDA v20 practice market data",
        data=True,
        streaming=True,
        trading=False,
        paper_trading=False,
        free_tier=(
            "free fxTrade Practice account and token; candles 120 req/s, one pricing stream "
            "with up to 20 instruments per connection"
        ),
        extras=(),
        verified="",
        notes=(
            "candle ts = start + granularity, complete candles only; volume = tick count",
            "pricing stream is chunked HTTP read with http.client in a thread",
        ),
        **_INFO_COMMON,
    )

    def __init__(
        self,
        *,
        price: str = "M",
        rest_url: str = REST_URL,
        stream_url: str = STREAM_URL,
        max_reconnects: int | None = None,
    ) -> None:
        if price not in _PRICE_KEYS:
            raise ValueError("price must be 'M' (mid), 'B' (bid) or 'A' (ask)")
        self.price = price
        self._rest = rest_url.rstrip("/")
        self._stream = stream_url.rstrip("/")
        self._max_reconnects = max_reconnects
        self._limiter = RateLimiter(20.0)

    def bars(self, symbol: str, interval: str, start: datetime, end: datetime) -> Table:
        start, end = g.check_window(start, end)
        seconds = g.interval_seconds(interval)
        instrument = _instrument(symbol)
        headers = auth_headers()
        rows: list[tuple[Any, ...]] = []
        cursor = start - timedelta(seconds=seconds)
        window = timedelta(seconds=seconds * _MAX_CANDLES)
        while cursor < end:
            upto = min(end, cursor + window)
            raw = request(
                "GET",
                f"{self._rest}/v3/instruments/{instrument}/candles",
                params={
                    "granularity": _GRANULARITY[interval],
                    "price": self.price,
                    "from": g.rfc3339(cursor),
                    "to": g.rfc3339(upto),
                },
                headers=headers,
                limiter=self._limiter,
            )
            rows.extend(parse_candles(g.loads(raw), seconds, self.price))
            cursor = upto
        return g.bars_table(instrument, rows, start, end)

    async def stream(self, symbols: Sequence[str], channels: Sequence[str]) -> AsyncIterator[Event]:
        if not symbols:
            raise ValueError("symbols must not be empty")
        unsupported = [c for c in channels if c not in ("quotes", "status")]
        if unsupported or not channels:
            raise AdapterError(
                f"OANDA streams 'quotes' and 'status' (FX has no trade prints), "
                f"got {list(channels)}"
            )
        instruments = ",".join(_instrument(s) for s in symbols)
        url = (
            f"{self._stream}/v3/accounts/{_account_id()}/pricing/stream?"
            + urllib.parse.urlencode({"instruments": instruments})
        )
        tradeable: dict[str, tuple[bool, date]] = {}
        async for message in reconnecting_lines(
            url, auth_headers(), max_reconnects=self._max_reconnects
        ):
            if message is RECONNECTED:
                yield _gap_log("oanda pricing stream reconnected; quotes in the gap are lost")
                continue
            for event in pricing_events(message, g.now_ns(), tradeable):  # type: ignore[arg-type]
                if isinstance(event, QuoteTick) and "quotes" not in channels:
                    continue
                if isinstance(event, StatusEvent) and "status" not in channels:
                    continue
                yield event

    async def close(self) -> None:
        return None


def _gap_log(message: str) -> LogEvent:
    now = g.now_ns()
    return LogEvent(ts_event=now, ts_init=now, level="warning", message=message, source="oanda")


# --------------------------------------------------------------------------- trading


def build_order(order: OrderRequest) -> dict[str, Any]:
    """OANDA ``POST /orders`` body for a request (raises ``ValueError`` naming the field)."""
    _, symbol = split_instrument(order.instrument)
    instrument = _instrument(symbol)
    if order.quantity <= 0:
        raise ValueError("quantity must be positive")
    if not order.client_order_id or len(order.client_order_id) > 128:
        raise ValueError("client_order_id must be 1-128 characters")
    units = order.quantity if order.side is Side.BUY else -order.quantity
    body: dict[str, Any] = {
        "instrument": instrument,
        "units": g.plain(units),
        "positionFill": "DEFAULT",
        "clientExtensions": {"id": order.client_order_id},
    }
    if order.order_type == "market":
        if order.price is not None:
            raise ValueError("market orders take no price")
        tif = {"day": "FOK", "gtc": "FOK", "fok": "FOK", "ioc": "IOC"}.get(order.time_in_force)
        body["type"] = "MARKET"
    elif order.order_type == "limit":
        if order.price is None or order.price <= 0:
            raise ValueError("limit orders need a positive price")
        tif = {"day": "GFD", "gtc": "GTC", "fok": "FOK", "ioc": "IOC"}.get(order.time_in_force)
        body["type"] = "LIMIT"
        body["price"] = g.plain(order.price)
    else:
        raise ValueError(
            f"order_type must be 'market' or 'limit' for OANDA, got {order.order_type!r}"
        )
    if tif is None:
        raise ValueError("time_in_force must be one of day, gtc, ioc, fok")
    body["timeInForce"] = tif
    return {"order": body}


@dataclass(slots=True)
class _Tracked:
    """What the broker remembers about an order it sent or saw (stream lines lack some fields)."""

    instrument: str
    side: Side
    quantity: Decimal
    order_type: str
    price: Decimal | None
    filled: Decimal = Decimal(0)


class OandaPracticeBroker:
    """OANDA practice broker: REST orders, transactions-stream events.

    A fill transaction carries no order size, so the broker remembers the size and filled
    quantity of every order it sent; ``restore_orders`` does the same for the orders an earlier
    run left working, so their later fills complete them instead of redefining their size.
    """

    info = ProviderInfo(
        name="oanda-practice",
        title="OANDA v20 practice trading",
        data=False,
        streaming=True,
        trading=True,
        paper_trading=True,
        free_tier="free practice account with simulated money",
        extras=(),
        verified="",
        time_in_force=("gtc", "day", "ioc", "fok"),
        notes=(
            "practice hosts only; the constructor rejects any other URL",
            "netting accounts only; hedged long+short positions raise",
            "market orders are FOK/IOC (day/gtc -> FOK, OANDA's default)",
        ),
        **_INFO_COMMON,
    )

    def __init__(
        self,
        *,
        rest_url: str = REST_URL,
        stream_url: str = STREAM_URL,
        max_reconnects: int | None = None,
    ) -> None:
        if rest_url.rstrip("/") != REST_URL or stream_url.rstrip("/") != STREAM_URL:
            raise ValueError("OandaPracticeBroker only talks to the fxpractice hosts")
        self._max_reconnects = max_reconnects
        self._limiter = RateLimiter(20.0)
        self._pump = g.EventPump()
        self._orders: dict[str, _Tracked] = {}

    def _call(self, method: str, path: str, body: Any = None) -> Any:
        raw = request(
            method,
            f"{REST_URL}/v3/accounts/{_account_id()}{path}",
            headers=auth_headers(),
            body=body,
            limiter=self._limiter,
        )
        return g.loads(raw) if raw else None

    async def connect(self) -> None:
        await asyncio.to_thread(self._call, "GET", "/summary")

    async def submit(self, order: OrderRequest) -> None:
        body = build_order(order)
        _, symbol = split_instrument(order.instrument)
        self._orders[order.client_order_id] = _Tracked(
            instrument=instrument_id(VENUE, _instrument(symbol)),
            side=order.side,
            quantity=order.quantity,
            order_type=order.order_type,
            price=order.price,
        )
        try:
            placed = await asyncio.to_thread(self._call, "POST", "/orders", body)
        except AdapterError as exc:
            status, detail = g.http_failure(exc)
            if g.ambiguous_submit(exc, status):
                raise UnknownOutcome(str(exc)) from None
            self._orders.pop(order.client_order_id, None)
            if status not in _REJECTIONS:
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
                    order_type=order.order_type,
                    price=order.price,
                    reason=g.json_message(detail),
                )
            )
        else:
            if not isinstance(placed, dict) or "orderCreateTransaction" not in placed:
                raise UnknownOutcome("OANDA submit reply lacks an order transaction")

    async def cancel(self, client_order_id: str) -> None:
        specifier = urllib.parse.quote("@" + client_order_id, safe="@")
        await asyncio.to_thread(self._call, "PUT", f"/orders/{specifier}/cancel")

    def restore_orders(self, orders: Sequence[RestoredOrder]) -> None:
        """Remember the size and filled quantity of the orders an earlier run left working."""
        for order in orders:
            _, symbol = split_instrument(order.instrument)
            self._orders[order.client_order_id] = _Tracked(
                instrument=instrument_id(VENUE, _instrument(symbol)),
                side=order.side,
                quantity=order.quantity,
                order_type=order.order_type,
                price=order.price,
                filled=order.filled,
            )

    async def account(self) -> AccountEvent:
        raw = (await asyncio.to_thread(self._call, "GET", "/summary"))["account"]
        now = g.now_ns()
        return AccountEvent(
            ts_event=now,
            ts_init=now,
            currency=str(raw["currency"]),
            cash=g.dec(raw["balance"], "balance"),
            equity=g.dec(raw["NAV"], "NAV"),
            buying_power=g.dec(raw["marginAvailable"], "marginAvailable"),
            margin_used=g.dec(raw.get("marginUsed", "0"), "marginUsed"),
        )

    async def positions(self) -> list[PositionEvent]:
        raw = (await asyncio.to_thread(self._call, "GET", "/openPositions"))["positions"]
        now = g.now_ns()
        out = []
        for p in raw:
            long_units = g.dec(p["long"].get("units", "0"), "long.units")
            short_units = g.dec(p["short"].get("units", "0"), "short.units")
            if long_units and short_units:
                raise AdapterError(
                    f"{p['instrument']} has long and short units (hedged account); unsupported"
                )
            side = p["long"] if long_units else p["short"]
            units = long_units + short_units
            if not units:
                continue
            out.append(
                PositionEvent(
                    ts_event=now,
                    ts_init=now,
                    instrument=instrument_id(VENUE, str(p["instrument"])),
                    quantity=units,
                    average_price=g.dec(side["averagePrice"], "averagePrice"),
                    settled=units,
                    realized_pnl=g.dec(p.get("pl", "0"), "pl"),
                )
            )
        return out

    def transaction_events(self, tx: dict[str, Any], ts_init: int) -> list[Event]:
        """Map one transactions-stream line to events (updates per-order fill tracking)."""
        kind = tx.get("type")
        ts_event = g.rfc3339_ns(tx["time"], "time") if tx.get("time") else ts_init
        if kind in ("MARKET_ORDER", "LIMIT_ORDER"):
            client = (tx.get("clientExtensions") or {}).get("id")
            if not client:
                return []  # not placed through this adapter
            order = self._track(client, tx, "market" if kind == "MARKET_ORDER" else "limit")
            return [self._event(client, order, OrderState.ACCEPTED, ts_event, ts_init, tx)]
        if kind == "ORDER_FILL":
            client = tx.get("clientOrderID")
            if not client:
                return [_gap_log(f"fill {tx.get('id')} for an order without a client id ignored")]
            units = g.dec(tx["units"], "units")
            order = self._orders.get(client) or self._track(client, tx, "market")
            order.filled += abs(units)
            state = (
                OrderState.FILLED if order.filled >= order.quantity else OrderState.PARTIALLY_FILLED
            )
            fill = FillEvent(
                ts_event=ts_event,
                ts_init=ts_init,
                client_order_id=client,
                instrument=order.instrument,
                side=Side.BUY if units > 0 else Side.SELL,
                price=g.dec(tx["price"], "price"),
                quantity=abs(units),
                fee=g.dec(tx.get("commission", "0"), "commission"),
                trade_id=str(tx.get("id", "")),
            )
            return [fill, self._event(client, order, state, ts_event, ts_init, tx)]
        if kind == "ORDER_CANCEL":
            client = tx.get("clientOrderID")
            order = self._orders.get(client) if client else None
            if not client or order is None:  # the cancel carries no instrument or size
                return [_gap_log(f"cancel of untracked order {tx.get('orderID')} ignored")]
            return [self._event(client, order, OrderState.CANCELED, ts_event, ts_init, tx)]
        if kind in ("MARKET_ORDER_REJECT", "LIMIT_ORDER_REJECT"):
            client = (tx.get("clientExtensions") or {}).get("id")
            if not client:
                return []
            order = self._orders.get(client) or self._track(
                client, tx, "market" if kind.startswith("MARKET") else "limit"
            )
            return [self._event(client, order, OrderState.REJECTED, ts_event, ts_init, tx)]
        if kind == "ORDER_CANCEL_REJECT":
            who = tx.get("clientOrderID") or tx.get("orderID")
            return [_gap_log(f"cancel of order {who} rejected")]
        return []  # HEARTBEAT, financing, funding, ...

    def _track(self, client: str, tx: dict[str, Any], order_type: str) -> _Tracked:
        units = g.dec(tx["units"], "units")
        price = g.dec(tx["price"], "price") if tx.get("price") is not None else None
        previous = self._orders.get(client)
        order = _Tracked(
            instrument=instrument_id(VENUE, str(tx["instrument"])),
            side=Side.BUY if units > 0 else Side.SELL,
            quantity=abs(units),
            order_type=order_type,
            price=price,
            filled=previous.filled if previous else Decimal(0),
        )
        self._orders[client] = order
        return order

    @staticmethod
    def _event(
        client: str,
        order: _Tracked,
        state: OrderState,
        ts_event: int,
        ts_init: int,
        tx: dict[str, Any],
    ) -> OrderEvent:
        return OrderEvent(
            ts_event=ts_event,
            ts_init=ts_init,
            client_order_id=client,
            instrument=order.instrument,
            state=state,
            side=order.side,
            quantity=order.quantity,
            order_type=order.order_type,
            price=order.price,
            filled=order.filled,
            venue_order_id=str(tx.get("orderID") or tx.get("id") or ""),
            reason=str(tx.get("rejectReason") or tx.get("reason") or ""),
        )

    async def _transactions(self) -> AsyncIterator[Event]:
        url = f"{STREAM_URL}/v3/accounts/{_account_id()}/transactions/stream"
        async for message in reconnecting_lines(
            url, auth_headers(), max_reconnects=self._max_reconnects
        ):
            if message is RECONNECTED:
                yield _gap_log("oanda transaction stream reconnected; reconcile orders")
                continue
            for event in self.transaction_events(message, g.now_ns()):  # type: ignore[arg-type]
                yield event

    async def events(self) -> AsyncIterator[Event]:
        self._pump.start(self._transactions)
        async for event in self._pump.iterate():
            yield event

    async def close(self) -> None:
        await self._pump.close()
