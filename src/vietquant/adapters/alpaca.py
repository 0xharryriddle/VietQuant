"""Alpaca: US equity market data (free IEX feed) and the paper-trading broker.

Market data (``AlpacaData``): historical bars from ``data.alpaca.markets/v2/stocks/bars`` and a
WebSocket stream (trades, quotes, minute bars) from ``stream.data.alpaca.markets/v2/{feed}``.
The default ``feed="iex"`` is the free Basic-plan feed (IEX volume only, a few percent of the
consolidated tape; 30 stream symbols, 1 connection, 200 REST calls/min, SIP history delayed
15 minutes).  Alpaca stamps a bar with its *start*; ``ts`` here is the bar *close*
(start + interval).  A daily bar (all trades of one New York date) is stamped at 16:00 New York
time of that date, the US daily close of :mod:`vietquant.data.sessions`, so it keeps its trading
date (start + 24 h would be the next date's midnight).  Its prices are final at the close;
Alpaca adds extended-hours prints (to 20:00) to the volume only.

Trading (``AlpacaPaperBroker``): orders, cancel, account, positions through
``paper-api.alpaca.markets`` and fills/order states from the ``trade_updates`` WebSocket.  The
broker refuses any base URL other than the paper host.  Order mapping: ``market``/``limit`` with
tif ``day``/``gtc``/``ioc``/``fok``; ``MOO``/``LOO`` use tif ``opg`` and ``MOC``/``LOC`` tif
``cls`` (market or limit type).  HTTP 400/403/422 refusals become ``REJECTED`` ``OrderEvent``s
(no stream reports them); other failures raise ``AdapterError``.  Commission is reported as 0
(Alpaca is commission-free; regulatory fees are not in ``trade_updates``).

Credentials: ``ALPACA_API_KEY_ID`` and ``ALPACA_API_SECRET_KEY``, read at call time.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Sequence
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any
from urllib.parse import quote
from zoneinfo import ZoneInfo

from vietquant.adapters import _global as g
from vietquant.adapters._http import RateLimiter, request
from vietquant.adapters._ws import RECONNECTED, stream_messages
from vietquant.adapters.base import (
    AdapterError,
    OrderRequest,
    ProviderInfo,
    UnknownOutcome,
    credential,
)
from vietquant.core.domain import Side
from vietquant.data.sessions import daily_close
from vietquant.runtime.events import (
    AccountEvent,
    BarEvent,
    Event,
    FillEvent,
    LogEvent,
    OrderEvent,
    OrderState,
    PositionEvent,
    QuoteTick,
    TradeTick,
    instrument_id,
    split_instrument,
)
from vietquant.tables import Table

KEY_ENV = "ALPACA_API_KEY_ID"
SECRET_ENV = "ALPACA_API_SECRET_KEY"
VENUE = "ALPACA"
DATA_URL = "https://data.alpaca.markets"
STREAM_URL = "wss://stream.data.alpaca.markets/v2"
PAPER_URL = "https://paper-api.alpaca.markets"
_NEW_YORK = ZoneInfo("America/New_York")
PAPER_STREAM_URL = "wss://paper-api.alpaca.markets/stream"

_TIMEFRAMES = {
    "1m": "1Min",
    "5m": "5Min",
    "15m": "15Min",
    "30m": "30Min",
    "1h": "1Hour",
    "4h": "4Hour",
    "1d": "1Day",
    "1w": "1Week",
}
_CHANNELS = {"trades": "trades", "quotes": "quotes", "bars": "bars"}
_TIFS = {"day": "day", "gtc": "gtc", "ioc": "ioc", "fok": "fok"}
_AUCTION_TYPES = {  # venue order type -> (Alpaca type, time_in_force)
    "MOO": ("market", "opg"),
    "LOO": ("limit", "opg"),
    "MOC": ("market", "cls"),
    "LOC": ("limit", "cls"),
}
_REJECTIONS = {400, 403, 422}

_INFO = ProviderInfo(
    name="alpaca",
    title="Alpaca market data v2 (IEX free feed)",
    markets=("us.equity",),
    data=True,
    streaming=True,
    trading=False,
    paper_trading=False,
    requires_key=True,
    free_tier=(
        "Basic plan: free key (paper account suffices); IEX-only real-time data, SIP history "
        "except the latest 15 minutes, 30 stream symbols, 1 connection, 200 REST calls/min"
    ),
    terms_url="https://alpaca.markets/disclosures",
    docs_url="https://docs.alpaca.markets/us/docs/about-market-data-api",
    env=(KEY_ENV, SECRET_ENV),
    extras=("live",),
    verified="",
    notes=(
        "bar ts = bar close (Alpaca stamps bar start)",
        "stream sizes are Alpaca's units (quote sizes are round lots on SIP)",
        "trade corrections/cancels surface as warning LogEvents, not applied to prior ticks",
    ),
)


def _keys() -> tuple[str, str]:
    key, secret = credential(KEY_ENV), credential(SECRET_ENV)
    assert key is not None and secret is not None
    return key, secret


def auth_headers() -> dict[str, str]:
    """REST authentication headers from the environment (raises ``MissingCredentials``)."""
    key, secret = _keys()
    return {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}


def _bar(
    raw: dict[str, Any], seconds: int
) -> tuple[datetime, Decimal, Decimal, Decimal, Decimal, Decimal]:
    try:
        opened = g.rfc3339_ns(raw["t"], "t")
        values = (raw["o"], raw["h"], raw["l"], raw["c"], raw["v"])
    except KeyError as exc:
        raise AdapterError(f"Alpaca bar lacks field {exc.args[0]!r}") from None
    if seconds == 86400:  # the New York trading date's close, not the next midnight
        close = daily_close(g.ns_to_datetime(opened).astimezone(_NEW_YORK).date(), "us")
    else:
        close = g.ns_to_datetime(opened + seconds * 1_000_000_000)
    o, h, low, c, v = (g.dec(x, n) for x, n in zip(values, "ohlcv", strict=True))
    return close, o, h, low, c, v


def parse_bars_page(payload: dict[str, Any], symbol: str, seconds: int) -> list[tuple[Any, ...]]:
    """Rows ``(close, o, h, l, c, v)`` of one ``/v2/stocks/bars`` page."""
    bars = payload.get("bars") or {}
    if not isinstance(bars, dict):
        raise AdapterError("Alpaca bars payload has an unexpected shape")
    return [_bar(raw, seconds) for raw in bars.get(symbol, [])]


def data_events(messages: Sequence[dict[str, Any]], ts_init: int) -> list[Event]:
    """Map one decoded data-stream array (documented ``T`` = t/q/b/c/x/error) to events."""
    out: list[Event] = []
    for msg in messages:
        kind = msg.get("T")
        if kind == "error":
            raise AdapterError(f"Alpaca stream error {msg.get('code')}: {msg.get('msg')}")
        if kind not in ("t", "q", "b", "c", "x"):
            continue  # success / subscription / unsupported channels
        instrument = instrument_id(VENUE, str(msg["S"]))
        ts_event = g.rfc3339_ns(msg["t"], "t")
        if kind == "t":
            out.append(
                TradeTick(
                    ts_event=ts_event,
                    ts_init=ts_init,
                    instrument=instrument,
                    price=g.dec(msg["p"], "p"),
                    size=g.dec(msg["s"], "s"),
                    trade_id=str(msg.get("i", "")),
                )
            )
        elif kind == "q":
            out.append(
                QuoteTick(
                    ts_event=ts_event,
                    ts_init=ts_init,
                    instrument=instrument,
                    bid=g.dec(msg["bp"], "bp") or None,
                    bid_size=g.dec(msg["bs"], "bs"),
                    ask=g.dec(msg["ap"], "ap") or None,
                    ask_size=g.dec(msg["as"], "as"),
                )
            )
        elif kind == "b":
            out.append(
                BarEvent(
                    ts_event=ts_event + 60 * 1_000_000_000,  # Alpaca stamps the bar start
                    ts_init=ts_init,
                    instrument=instrument,
                    interval="1m",
                    open=g.dec(msg["o"], "o"),
                    high=g.dec(msg["h"], "h"),
                    low=g.dec(msg["l"], "l"),
                    close=g.dec(msg["c"], "c"),
                    volume=g.dec(msg["v"], "v"),
                )
            )
        else:
            what = "correction" if kind == "c" else "cancel/error"
            out.append(
                LogEvent(
                    ts_event=ts_event,
                    ts_init=ts_init,
                    level="warning",
                    message=f"trade {what} for {instrument}; earlier ticks are not rewritten",
                    source="alpaca",
                )
            )
    return out


class AlpacaData:
    """Alpaca market data: ``bars`` over REST, ``stream`` over WebSocket."""

    info = _INFO

    def __init__(
        self,
        feed: str = "iex",
        *,
        data_url: str = DATA_URL,
        stream_url: str = STREAM_URL,
        max_reconnects: int | None = None,
    ) -> None:
        if feed not in ("iex", "sip", "delayed_sip"):
            raise ValueError("feed must be 'iex', 'sip' or 'delayed_sip'")
        self.feed = feed
        self._data_url = data_url.rstrip("/")
        self._stream_url = stream_url.rstrip("/")
        self._max_reconnects = max_reconnects
        self._limiter = RateLimiter(3.0)  # Basic plan: 200 calls/min

    def bars(self, symbol: str, interval: str, start: datetime, end: datetime) -> Table:
        start, end = g.check_window(start, end)
        seconds = g.interval_seconds(interval)
        ticker = g.strip_venue(symbol, VENUE)
        headers = auth_headers()
        params: dict[str, Any] = {
            "symbols": ticker,
            "timeframe": _TIMEFRAMES[interval],
            "start": g.rfc3339(start - timedelta(seconds=seconds)),  # bar start of first close
            "end": g.rfc3339(end),
            "feed": self.feed,
            "adjustment": "raw",
            "sort": "asc",
            "limit": 10000,
        }
        rows: list[tuple[Any, ...]] = []
        while True:
            raw = request(
                "GET",
                f"{self._data_url}/v2/stocks/bars",
                params=params,
                headers=headers,
                limiter=self._limiter,
            )
            page = g.loads(raw)
            rows.extend(parse_bars_page(page, ticker, seconds))
            token = page.get("next_page_token")
            if not token:
                break
            params = {**params, "page_token": token}
        return g.bars_table(ticker, rows, start, end)

    async def stream(self, symbols: Sequence[str], channels: Sequence[str]) -> AsyncIterator[Event]:
        wanted = _subscription(symbols, channels)
        key, secret = _keys()

        async def authenticate(ws: Any) -> None:
            await _expect(ws, "connected")
            await ws.send(json.dumps({"action": "auth", "key": key, "secret": secret}))
            await _expect(ws, "authenticated")

        async for message in stream_messages(
            f"{self._stream_url}/{self.feed}",
            [{"action": "subscribe", **wanted}],
            decode=g.loads,
            on_connect=authenticate,
            max_reconnects=self._max_reconnects,
        ):
            if message is RECONNECTED:
                yield LogEvent(
                    ts_event=g.now_ns(),
                    ts_init=g.now_ns(),
                    level="warning",
                    message="alpaca data stream reconnected; ticks in the gap are lost",
                    source="alpaca",
                )
                continue
            for event in data_events(
                message if isinstance(message, list) else [message], g.now_ns()
            ):
                yield event

    async def close(self) -> None:
        return None


def _subscription(symbols: Sequence[str], channels: Sequence[str]) -> dict[str, list[str]]:
    if not symbols:
        raise ValueError("symbols must not be empty")
    unknown = [c for c in channels if c not in _CHANNELS]
    if unknown or not channels:
        raise AdapterError(
            f"Alpaca streams channels {sorted(_CHANNELS)}; unsupported: {unknown or list(channels)}"
        )
    tickers = [g.strip_venue(s, VENUE) for s in symbols]
    return {_CHANNELS[c]: tickers for c in channels}


async def _expect(ws: Any, message: str) -> None:
    raw = await asyncio.wait_for(ws.recv(), timeout=10)
    for item in g.loads(raw):
        if item.get("T") == "error":
            raise AdapterError(f"Alpaca stream error {item.get('code')}: {item.get('msg')}")
        if item.get("T") == "success" and item.get("msg") == message:
            return
    raise AdapterError(f"Alpaca stream did not report {message!r}")


# --------------------------------------------------------------------------- trading


def build_order(order: OrderRequest) -> dict[str, str]:
    """Alpaca ``POST /v2/orders`` body for a request (raises ``ValueError`` naming the field)."""
    _, symbol = split_instrument(order.instrument)
    if order.quantity <= 0:
        raise ValueError("quantity must be positive")
    if not order.client_order_id or len(order.client_order_id) > 128:
        raise ValueError("client_order_id must be 1-128 characters")
    kind = order.order_type
    tif = _TIFS.get(order.time_in_force)
    if kind in _AUCTION_TYPES:
        kind, tif_auction = _AUCTION_TYPES[kind]
        if order.time_in_force != "day":
            raise ValueError(f"{order.order_type} orders take time_in_force 'day'")
        tif = tif_auction
    elif kind not in ("market", "limit"):
        raise ValueError(f"order_type must be market, limit, MOO, LOO, MOC or LOC, got {kind!r}")
    if tif is None:
        raise ValueError(f"time_in_force must be one of {sorted(_TIFS)}")
    body = {
        "symbol": symbol,
        "qty": g.plain(order.quantity),
        "side": order.side.value,
        "type": kind,
        "time_in_force": tif,
        "client_order_id": order.client_order_id,
    }
    if kind == "limit":
        if order.price is None or order.price <= 0:
            raise ValueError("limit orders need a positive price")
        body["limit_price"] = g.plain(order.price)
    elif order.price is not None:
        raise ValueError("market orders take no price")
    return body


def _order_type(raw: dict[str, Any]) -> str:
    kind = str(raw.get("type") or raw.get("order_type") or "market")
    tif = raw.get("time_in_force")
    auction: dict[tuple[str, object], str] = {("market", "opg"): "MOO", ("limit", "opg"): "LOO"}
    auction |= {("market", "cls"): "MOC", ("limit", "cls"): "LOC"}
    return auction.get((kind, tif), kind)


def _order_event(
    order: dict[str, Any], state: OrderState, ts_event: int, ts_init: int, reason: str = ""
) -> OrderEvent:
    limit = order.get("limit_price")
    return OrderEvent(
        ts_event=ts_event,
        ts_init=ts_init,
        client_order_id=str(order["client_order_id"]),
        instrument=instrument_id(VENUE, str(order["symbol"])),
        state=state,
        side=Side(order["side"]),
        quantity=g.dec(order["qty"], "qty"),
        order_type=_order_type(order),
        price=g.dec(limit, "limit_price") if limit is not None else None,
        filled=g.dec(order.get("filled_qty") or "0", "filled_qty"),
        venue_order_id=str(order.get("id", "")),
        reason=reason,
    )


_STATES = {
    "new": OrderState.ACCEPTED,
    "accepted": OrderState.ACCEPTED,
    "canceled": OrderState.CANCELED,
    "expired": OrderState.EXPIRED,
    "rejected": OrderState.REJECTED,
}


def trade_update_events(message: dict[str, Any], ts_init: int) -> list[Event]:
    """Map one documented ``trade_updates`` message (or stream control message) to events."""
    stream = message.get("stream")
    data = message.get("data") or {}
    if stream == "authorization":
        if data.get("status") != "authorized":
            raise AdapterError("Alpaca trade stream refused the credentials")
        return []
    if stream != "trade_updates":
        return []
    event, order = data.get("event"), data.get("order")
    if not isinstance(order, dict):
        raise AdapterError("trade_updates message lacks an 'order' object")
    stamp = data.get("timestamp") or order.get("updated_at")
    ts_event = g.rfc3339_ns(stamp, "timestamp") if stamp else ts_init
    if event in ("fill", "partial_fill"):
        fill = FillEvent(
            ts_event=ts_event,
            ts_init=ts_init,
            client_order_id=str(order["client_order_id"]),
            instrument=instrument_id(VENUE, str(order["symbol"])),
            side=Side(order["side"]),
            price=g.dec(data["price"], "price"),
            quantity=g.dec(data["qty"], "qty"),
            trade_id=str(data.get("execution_id", "")),
        )
        state = OrderState.FILLED if event == "fill" else OrderState.PARTIALLY_FILLED
        return [fill, _order_event(order, state, ts_event, ts_init)]
    if event in _STATES:
        reason = "rejected by Alpaca" if event == "rejected" else ""
        return [_order_event(order, _STATES[event], ts_event, ts_init, reason)]
    if event == "order_cancel_rejected":
        return [
            LogEvent(
                ts_event=ts_event,
                ts_init=ts_init,
                level="warning",
                message=f"cancel of order {order.get('client_order_id')} was rejected",
                source="alpaca",
            )
        ]
    return []  # pending_*, done_for_day, replaced, calculated, ...


class AlpacaPaperBroker:
    """Alpaca paper-trading broker (REST orders, ``trade_updates`` WebSocket events)."""

    info = ProviderInfo(
        name="alpaca-paper",
        title="Alpaca paper trading",
        markets=("us.equity",),
        data=False,
        streaming=True,
        trading=True,
        paper_trading=True,
        requires_key=True,
        free_tier="free paper account with simulated money; same keys as market data",
        terms_url="https://alpaca.markets/disclosures",
        docs_url="https://docs.alpaca.markets/us/docs/trading-api",
        env=(KEY_ENV, SECRET_ENV),
        extras=("live",),
        verified="",
        time_in_force=("gtc", "day", "ioc", "fok"),
        notes=(
            "paper host only; the constructor rejects any other base URL",
            "MOO/LOO map to tif opg, MOC/LOC to tif cls",
            "position realized_pnl is 0: the positions endpoint reports no realized P&L",
        ),
    )

    def __init__(
        self,
        *,
        base_url: str = PAPER_URL,
        stream_url: str = PAPER_STREAM_URL,
        max_reconnects: int | None = None,
    ) -> None:
        if base_url.rstrip("/") != PAPER_URL or stream_url != PAPER_STREAM_URL:
            raise ValueError(f"AlpacaPaperBroker only talks to {PAPER_URL}")
        self._base = PAPER_URL
        self._stream_url = stream_url
        self._max_reconnects = max_reconnects
        self._limiter = RateLimiter(3.0)
        self._pump = g.EventPump()
        self._venue_ids: dict[str, str] = {}

    def _call(self, method: str, path: str, body: Any = None) -> Any:
        raw = request(
            method, f"{self._base}{path}", headers=auth_headers(), body=body, limiter=self._limiter
        )
        return g.loads(raw) if raw else None

    async def connect(self) -> None:
        account = await asyncio.to_thread(self._call, "GET", "/v2/account")
        if account.get("status") != "ACTIVE":
            raise AdapterError(f"Alpaca account is not ACTIVE: {account.get('status')!r}")

    async def submit(self, order: OrderRequest) -> None:
        body = build_order(order)
        try:
            placed = await asyncio.to_thread(self._call, "POST", "/v2/orders", body)
        except AdapterError as exc:
            status, detail = g.http_failure(exc)
            if g.ambiguous_submit(exc, status):
                raise UnknownOutcome(str(exc)) from None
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
            return
        if not isinstance(placed, dict) or not placed.get("id"):
            raise UnknownOutcome("Alpaca submit reply lacks an order id")
        self._venue_ids[order.client_order_id] = str(placed["id"])

    async def cancel(self, client_order_id: str) -> None:
        venue_id = self._venue_ids.get(client_order_id)
        if venue_id is None:
            found = await asyncio.to_thread(
                self._call,
                "GET",
                f"/v2/orders:by_client_order_id?client_order_id={quote(client_order_id, safe='')}",
            )
            venue_id = str(found["id"])
        await asyncio.to_thread(self._call, "DELETE", f"/v2/orders/{quote(venue_id, safe='')}")

    async def account(self) -> AccountEvent:
        raw = await asyncio.to_thread(self._call, "GET", "/v2/account")
        now = g.now_ns()
        return AccountEvent(
            ts_event=now,
            ts_init=now,
            currency=str(raw["currency"]),
            cash=g.dec(raw["cash"], "cash"),
            equity=g.dec(raw["equity"], "equity"),
            buying_power=g.dec(raw["buying_power"], "buying_power"),
            margin_used=g.dec(raw.get("initial_margin") or "0", "initial_margin"),
        )

    async def positions(self) -> list[PositionEvent]:
        raw = await asyncio.to_thread(self._call, "GET", "/v2/positions")
        now = g.now_ns()
        return [
            PositionEvent(
                ts_event=now,
                ts_init=now,
                instrument=instrument_id(VENUE, str(p["symbol"])),
                quantity=g.dec(p["qty"], "qty"),
                average_price=g.dec(p["avg_entry_price"], "avg_entry_price"),
                settled=g.dec(p.get("qty_available", p["qty"]), "qty_available"),
            )
            for p in raw
        ]

    async def _updates(self) -> AsyncIterator[Event]:
        key, secret = _keys()

        async def authenticate(ws: Any) -> None:
            await ws.send(json.dumps({"action": "auth", "key": key, "secret": secret}))
            trade_update_events(g.loads(await ws.recv()), 0)  # raises if unauthorized

        async for message in stream_messages(
            self._stream_url,
            [{"action": "listen", "data": {"streams": ["trade_updates"]}}],
            decode=g.loads,
            on_connect=authenticate,
            max_reconnects=self._max_reconnects,
        ):
            if message is RECONNECTED:
                now = g.now_ns()
                yield LogEvent(
                    ts_event=now,
                    ts_init=now,
                    level="warning",
                    message="alpaca trade stream reconnected; reconcile orders and positions",
                    source="alpaca-paper",
                )
                continue
            for event in trade_update_events(message, g.now_ns()):
                yield event

    async def events(self) -> AsyncIterator[Event]:
        self._pump.start(self._updates)
        async for event in self._pump.iterate():
            yield event

    async def close(self) -> None:
        await self._pump.close()
