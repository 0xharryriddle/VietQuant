"""Binance spot: keyless market data (REST history + WebSocket streams) and the spot testnet.

``BinanceData`` uses only public endpoints.  History comes from ``/api/v3/klines`` (1000 rows
per page, paginated here); live data from the combined stream
``wss://stream.binance.com:9443/stream`` (``trade``, ``bookTicker``, ``depth@100ms``, ``kline``).
The order book follows Binance's documented procedure: buffer diffs, take a REST snapshot, drop
diffs with ``u <= lastUpdateId``, require the first kept diff to straddle ``lastUpdateId + 1``
and every later ``U`` to equal the previous ``u + 1``.  Any violation, and every reconnect,
emits a ``LogEvent`` and a fresh ``BookSnapshot``.

``BinanceTestnetBroker`` trades on ``testnet.binance.vision`` (fake money).  Orders, cancels
and account reads are HMAC-SHA256 signed REST calls.  Order and fill events come from the
user data stream through the WebSocket API (``userDataStream.subscribe.signature``), because
Binance retired the spot ``listenKey`` REST endpoints.

Limits: ``bookTicker`` has no exchange timestamp on spot, so quotes are stamped on receipt;
the global ``api.binance.com`` host answers HTTP 451 to some jurisdictions (pass
``base_url="https://data-api.binance.vision"`` for market data there).  The broker supports
market, limit and limit-maker orders only.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import re
import time
import uuid
from collections.abc import AsyncIterator, Sequence
from datetime import datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from vietquant.adapters import _http
from vietquant.adapters._crypto import (
    LocalBook,
    bars_table,
    check_interval,
    check_window,
    dec,
    decode_decimal,
    deltas,
    from_ms,
    log_event,
    now_ns,
    plain,
    rules_from_info,
)
from vietquant.adapters.base import (
    AdapterError,
    OrderRequest,
    ProviderInfo,
    RestoredOrder,
    UnknownOutcome,
    credential,
    is_post_only,
)
from vietquant.core.domain import Side
from vietquant.runtime.events import (
    NO_MATCH,
    SELF_TRADE,
    WOULD_TAKE,
    AccountEvent,
    BarEvent,
    BookSnapshot,
    Event,
    FillEvent,
    OrderEvent,
    OrderState,
    PositionEvent,
    QuoteTick,
    TradeTick,
    instrument_id,
    split_instrument,
)

if TYPE_CHECKING:
    from vietquant.markets.base import MarketRules
    from vietquant.tables import Table

VENUE = "BINANCE"
INTERVALS = (
    "1s", "1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h", "6h", "8h", "12h", "1d", "3d", "1w",
)  # fmt: skip  # "1M" (calendar month) is not supported: its length is not fixed
CHANNELS = ("trades", "quotes", "book", "bars")
_KLINE_LIMIT = 1000
_RETRY_SNAPSHOTS = 5
_SYMBOL = re.compile(r"^[A-Z0-9]{2,20}$")
_CLIENT_ID = re.compile(r"^[A-Za-z0-9_.:/-]{1,36}$")
#: The only hosts ``BinanceTestnetBroker`` signs requests for: it has no mainnet gate, so a
#: mainnet URL would trade real money without ``VIETQUANT_ALLOW_MAINNET`` or a notional cap.
_TESTNET_HOSTS = frozenset({"testnet.binance.vision", "ws-api.testnet.binance.vision"})


def _symbol(value: str) -> str:
    """``"btc/usdt"``, ``"BTC-USDT"`` or ``"BTCUSDT"`` -> ``"BTCUSDT"``; ValueError otherwise."""
    cleaned = value.replace("/", "").replace("-", "").upper() if isinstance(value, str) else ""
    if not _SYMBOL.match(cleaned):
        raise ValueError(f"symbol {value!r} is not a Binance spot symbol such as 'BTCUSDT'")
    return cleaned


def sign(secret: str, payload: str) -> str:
    """HMAC-SHA256 hex digest Binance expects as ``signature``."""
    return hmac.new(secret.encode(), payload.encode(), hashlib.sha256).hexdigest()


# ----------------------------------------------------------------------------- order book sync
class BinanceBookSync:
    """Per-symbol diff-depth state machine (pure: no I/O, so gaps are testable).

    ``feed`` returns ``(deltas, status)`` with ``status`` ``"ok"``, ``"need_snapshot"`` (no
    snapshot loaded yet) or ``"gap"`` (continuity broken, snapshot discarded).  After either of
    the last two the caller fetches a snapshot, calls ``load_snapshot`` and feeds the diff again.
    """

    def __init__(self, instrument: str) -> None:
        self.instrument = instrument
        self.last_id = 0
        self._state = "need_snapshot"  # -> "bridging" -> "live"
        self.book = LocalBook()

    def reset(self) -> None:
        self._state = "need_snapshot"
        self.last_id = 0
        self.book.clear()

    def load_snapshot(self, payload: dict[str, Any], ts_init: int) -> BookSnapshot:
        self.book.clear()
        for side, key in ((Side.BUY, "bids"), (Side.SELL, "asks")):
            for price, size in payload[key]:
                self.book.set_level(side, dec(price, key), dec(size, key))
        self.last_id = int(payload["lastUpdateId"])
        self._state = "bridging"
        return self.book.snapshot(self.instrument, ts_init, ts_init, self.last_id)

    def feed(self, diff: dict[str, Any], ts_init: int) -> tuple[list[Any], str]:
        if self._state == "need_snapshot":
            return [], "need_snapshot"
        first, last = int(diff["U"]), int(diff["u"])
        if last <= self.last_id:
            return [], "ok"  # already contained in the snapshot / replayed
        if self._state == "bridging":
            if first > self.last_id + 1:
                self._state = "need_snapshot"
                return [], "gap"
        elif first != self.last_id + 1:
            self._state = "need_snapshot"
            return [], "gap"
        self._state = "live"
        self.last_id = last
        ts_event = int(diff.get("E", 0)) * 1_000_000 or ts_init
        changes: list[tuple[Side, Decimal, Decimal]] = []
        for side, key in ((Side.BUY, "b"), (Side.SELL, "a")):
            for price, size in diff[key]:
                p, s = dec(price, key), dec(size, key)
                self.book.set_level(side, p, s)
                changes.append((side, p, s))
        return deltas(self.instrument, ts_event, ts_init, last, changes), "ok"


# ----------------------------------------------------------------------------- data provider
class BinanceData:
    """Public Binance spot data.  ``bars`` is blocking; ``stream`` is an async generator."""

    info = ProviderInfo(
        name="binance",
        title="Binance spot (public market data)",
        markets=("crypto.spot",),
        data=True,
        streaming=True,
        trading=False,
        paper_trading=False,
        requires_key=False,
        free_tier=(
            "Keyless public REST and WebSocket; REST weight limit 6000/minute/IP "
            "(klines weight 2), WebSocket 1024 streams per connection, connections last 24h"
        ),
        terms_url="https://developers.binance.com/en/docs/products/spot/PROD-TERMS-OF-USE",
        docs_url="https://developers.binance.com/en/docs/products/spot/rest-api",
        extras=("live",),
        verified=(
            "2026-11-20: public klines BTCUSDT 1m (30 h, 3 pages) and 1d, exchangeInfo, and the "
            "combined WebSocket for 80 s (trade, bookTicker, depth@100ms with REST snapshot sync, "
            "one closed kline_1m bar); binance.com blocks some countries (HTTP 451)"
        ),
        notes=(
            "bars are bar-close stamped (closeTime + 1 ms) and closed bars only",
            "spot bookTicker has no exchange time: quotes carry the receive time",
        ),
    )

    def __init__(
        self,
        *,
        base_url: str = "https://api.binance.com",
        ws_url: str = "wss://stream.binance.com:9443",
        bar_interval: str = "1m",
        depth_interval_ms: int = 100,
        snapshot_limit: int = 1000,
        requests_per_second: float = 10.0,
    ) -> None:
        check_interval(bar_interval, INTERVALS, "binance")
        if depth_interval_ms not in (100, 1000):
            raise ValueError("depth_interval_ms must be 100 or 1000")
        if snapshot_limit not in (5, 10, 20, 50, 100, 500, 1000, 5000):
            raise ValueError("snapshot_limit must be one of 5, 10, 20, 50, 100, 500, 1000, 5000")
        self._base = base_url.rstrip("/")
        self._ws = ws_url.rstrip("/")
        self.bar_interval = bar_interval
        self.depth_interval_ms = depth_interval_ms
        self.snapshot_limit = snapshot_limit
        self._limiter = _http.RateLimiter(requests_per_second)

    # ------------------------------------------------------------------------------- REST
    def bars(self, symbol: str, interval: str, start: datetime, end: datetime) -> Table:
        """Closed bars with ``start <= bar close <= end``, oldest first (pages of 1000)."""
        sym = _symbol(symbol)
        seconds = check_interval(interval, INTERVALS, "binance")
        start_ms, end_ms = check_window(start, end)
        step = seconds * 1000
        horizon = min(end_ms, now_ns() // 1_000_000)  # a bar closing in the future is not final
        cursor = max(0, start_ms - step)  # openTime of the first bar that can close >= start
        last_open = end_ms - step
        rows = []
        while cursor <= last_open:
            page = _http.get_json(
                f"{self._base}/api/v3/klines",
                params={
                    "symbol": sym,
                    "interval": interval,
                    "startTime": cursor,
                    "endTime": last_open,
                    "limit": _KLINE_LIMIT,
                },
                limiter=self._limiter,
            )
            if not isinstance(page, list):
                raise AdapterError(f"klines {sym}: expected a list, got {type(page).__name__}")
            if not page:
                break
            for row in page:
                try:
                    close_ms = int(row[6]) + 1
                    parsed = (
                        from_ms(close_ms),
                        *(float(dec(row[i], f"kline[{i}]")) for i in range(1, 6)),
                    )
                except (IndexError, TypeError, ValueError) as exc:
                    raise AdapterError(f"klines {sym}: malformed row {row!r}: {exc}") from None
                if start_ms <= close_ms <= horizon:
                    rows.append(parsed)
            next_cursor = int(page[-1][0]) + 1
            if next_cursor <= cursor:
                raise AdapterError(f"klines {sym}: pagination made no progress at {cursor}")
            cursor = next_cursor
            if len(page) < _KLINE_LIMIT:
                break
        return bars_table(sym, rows)

    def rules(self, symbol: str) -> MarketRules:
        """``markets.crypto.spot_for`` rules built from this symbol's tick and lot filters."""
        return rules_from_info(self.symbol_info(symbol))

    def symbol_info(self, symbol: str) -> dict[str, Any]:
        """Tick size, lot step, minimums and status from ``exchangeInfo`` (exact ``Decimal``)."""
        sym = _symbol(symbol)
        payload = _http.get_json(
            f"{self._base}/api/v3/exchangeInfo",
            params={"symbol": sym},
            limiter=self._limiter,
        )
        try:
            entry = payload["symbols"][0]
            filters = {f["filterType"]: f for f in entry["filters"]}
            notional = filters.get("NOTIONAL") or filters.get("MIN_NOTIONAL") or {}
            return {
                "symbol": entry["symbol"],
                "base": entry["baseAsset"],
                "quote": entry["quoteAsset"],
                "status": entry["status"],
                "tick_size": dec(filters["PRICE_FILTER"]["tickSize"], "tickSize"),
                "lot_size": dec(filters["LOT_SIZE"]["stepSize"], "stepSize"),
                "min_qty": dec(filters["LOT_SIZE"]["minQty"], "minQty"),
                "max_qty": dec(filters["LOT_SIZE"]["maxQty"], "maxQty"),
                "min_notional": dec(notional.get("minNotional", "0"), "minNotional"),
                "order_types": tuple(entry.get("orderTypes", ())),
            }
        except (KeyError, IndexError, TypeError) as exc:
            raise AdapterError(f"exchangeInfo {sym}: unexpected payload ({exc!r})") from None

    # ----------------------------------------------------------------------------- streaming
    def stream(self, symbols: Sequence[str], channels: Sequence[str]) -> AsyncIterator[Event]:
        """Live events.  ``channels``: ``trades``, ``quotes``, ``book`` and/or ``bars``."""
        if not symbols:
            raise ValueError("symbols must not be empty")
        unknown = [c for c in channels if c not in CHANNELS]
        if unknown or not channels:
            raise AdapterError(f"binance streams support {CHANNELS}; got {list(channels)}")
        syms = [_symbol(s) for s in symbols]
        return self._stream(syms, list(dict.fromkeys(channels)))

    def _stream_names(self, syms: Sequence[str], channels: Sequence[str]) -> list[str]:
        suffix = {
            "trades": "trade",
            "quotes": "bookTicker",
            "book": f"depth@{self.depth_interval_ms}ms",
            "bars": f"kline_{self.bar_interval}",
        }
        return [f"{s.lower()}@{suffix[c]}" for s in syms for c in channels]

    async def _stream(self, syms: list[str], channels: list[str]) -> AsyncIterator[Event]:
        from vietquant.adapters._ws import RECONNECTED, stream_messages

        url = f"{self._ws}/stream?streams={'/'.join(self._stream_names(syms, channels))}"
        syncs = {s: BinanceBookSync(instrument_id(VENUE, s)) for s in syms}
        retries = dict.fromkeys(syms, 0)
        async for message in stream_messages(url, decode=decode_decimal):
            if message is RECONNECTED:
                for sync in syncs.values():
                    sync.reset()
                yield log_event("binance", "warning", "websocket reconnected; resyncing books")
                continue
            if not isinstance(message, dict):
                continue
            if "code" in message and "data" not in message:
                raise AdapterError(
                    f"binance stream error {message.get('code')}: {message.get('msg')}"
                )
            data = message.get("data")
            if not isinstance(data, dict):
                continue  # subscription acknowledgements
            ts_init = now_ns()
            if data.get("e") == "depthUpdate":
                sync = syncs.get(str(data["s"]))
                if sync is None:
                    continue
                async for event in self._sync_book(sync, data, ts_init, retries):
                    yield event
                continue
            for event in decode_stream_message(data, ts_init):
                yield event

    async def _sync_book(
        self, sync: BinanceBookSync, diff: dict[str, Any], ts_init: int, retries: dict[str, int]
    ) -> AsyncIterator[Event]:
        symbol = str(diff["s"])
        events, status = sync.feed(diff, ts_init)
        while status != "ok":
            retries[symbol] += 1
            if retries[symbol] > _RETRY_SNAPSHOTS:
                raise AdapterError(
                    f"binance {symbol}: book did not resync after {_RETRY_SNAPSHOTS} snapshots"
                )
            if status == "gap":
                yield log_event(
                    "binance",
                    "warning",
                    "order book sequence gap; resyncing from a REST snapshot",
                    symbol=symbol,
                    last_update_id=sync.last_id,
                    first_update_id=diff["U"],
                )
            snapshot = await asyncio.to_thread(
                _http.get_json,
                f"{self._base}/api/v3/depth",
                params={"symbol": symbol, "limit": self.snapshot_limit},
                limiter=self._limiter,
            )
            yield sync.load_snapshot(snapshot, now_ns())
            events, status = sync.feed(diff, ts_init)
        retries[symbol] = 0
        for event in events:
            yield event

    async def close(self) -> None:  # stateless: streams stop when their consumer stops
        return None


def decode_stream_message(data: dict[str, Any], ts_init: int) -> list[Event]:
    """Map one ``trade``, ``bookTicker`` or closed ``kline`` payload to events (else ``[]``)."""
    kind = data.get("e")
    try:
        if kind == "trade":
            return [
                TradeTick(
                    ts_event=int(data["T"]) * 1_000_000,
                    ts_init=ts_init,
                    instrument=instrument_id(VENUE, str(data["s"])),
                    price=dec(data["p"], "p"),
                    size=dec(data["q"], "q"),
                    aggressor=Side.SELL if data["m"] else Side.BUY,  # m: buyer is the maker
                    trade_id=str(data["t"]),
                )
            ]
        if kind is None and "b" in data and "a" in data and "u" in data:  # bookTicker
            return [
                QuoteTick(
                    ts_event=ts_init,
                    ts_init=ts_init,
                    instrument=instrument_id(VENUE, str(data["s"])),
                    bid=dec(data["b"], "b"),
                    bid_size=dec(data["B"], "B"),
                    ask=dec(data["a"], "a"),
                    ask_size=dec(data["A"], "A"),
                )
            ]
        if kind == "kline":
            k = data["k"]
            if not k["x"]:
                return []  # still forming
            return [
                BarEvent(
                    ts_event=(int(k["T"]) + 1) * 1_000_000,
                    ts_init=ts_init,
                    instrument=instrument_id(VENUE, str(k["s"])),
                    interval=str(k["i"]),
                    open=dec(k["o"], "o"),
                    high=dec(k["h"], "h"),
                    low=dec(k["l"], "l"),
                    close=dec(k["c"], "c"),
                    volume=dec(k["v"], "v"),
                )
            ]
    except (KeyError, TypeError) as exc:
        raise AdapterError(
            f"binance stream: malformed {kind or 'quote'} message ({exc!r})"
        ) from None
    return []


# ----------------------------------------------------------------------------- testnet broker
_STATE = {
    "NEW": OrderState.ACCEPTED,
    "PARTIALLY_FILLED": OrderState.PARTIALLY_FILLED,
    "FILLED": OrderState.FILLED,
    "CANCELED": OrderState.CANCELED,
    "REJECTED": OrderState.REJECTED,
    "EXPIRED": OrderState.EXPIRED,
    "EXPIRED_IN_MATCH": OrderState.EXPIRED,
}
#: Documented statuses that change no order state here: an order of an order list waiting for
#: its working order, and a cancel request the exchange notes as unused.
_TRANSIENT = frozenset({"PENDING_NEW", "PENDING_CANCEL"})
#: The ``-2010`` (NEW_ORDER_REJECTED) message for a ``LIMIT_MAKER`` order that would take
#: liquidity (Binance spot API error list).
_WOULD_TAKE_MESSAGE = "Order would immediately match and take."
_TIF = {"gtc": "GTC", "ioc": "IOC", "fok": "FOK"}
#: HTTP 4xx codes that mean "the request itself is wrong" and not "the order was refused".
_NOT_REJECTIONS = {-1003, -1015, -1021, -1022, -2014, -2015}
_ORDER_NOT_FOUND = -2013  # GET /api/v3/order: "Order does not exist."
_HTTP_ERROR = re.compile(r"HTTP (\d+): (.*)$", re.DOTALL)
_CLOSED = object()


class _Failure:
    """Queue item that makes ``events()`` raise: the user stream gave up."""

    __slots__ = ("error",)

    def __init__(self, error: AdapterError) -> None:
        self.error = error


def parse_error(exc: AdapterError) -> tuple[int | None, int | None, str]:
    """``(http_status, binance_code, message)`` from an ``AdapterError`` raised by ``_http``."""
    match = _HTTP_ERROR.search(str(exc))
    if match is None:
        return None, None, str(exc)
    status, body = int(match.group(1)), match.group(2)
    try:
        payload = json.loads(body)
        return status, int(payload["code"]), str(payload.get("msg", ""))
    except (ValueError, KeyError, TypeError):
        return status, None, body.strip()


def decode_order_row(row: dict[str, Any], ts_init: int) -> OrderEvent | None:
    """One ``GET /api/v3/order`` or ``/api/v3/openOrders`` row -> ``OrderEvent`` (``None`` for
    a status this adapter does not map)."""
    try:
        state = _STATE.get(str(row["status"]))
        if state is None:
            return None
        kind = str(row["type"]).lower()
        return OrderEvent(
            ts_event=int(row["updateTime"]) * 1_000_000,
            ts_init=ts_init,
            client_order_id=str(row["clientOrderId"]),
            instrument=instrument_id(VENUE, str(row["symbol"])),
            state=state,
            side=Side.BUY if row["side"] == "BUY" else Side.SELL,
            quantity=dec(row["origQty"], "origQty"),
            order_type=kind,
            price=None if kind == "market" else dec(row["price"], "price"),
            filled=dec(row["executedQty"], "executedQty"),
            venue_order_id=str(row["orderId"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise AdapterError(f"binance order row malformed ({exc!r})") from None


def order_params(order: OrderRequest) -> dict[str, str]:
    """Binance ``POST /api/v3/order`` parameters for ``order``; ``ValueError`` if unsupported."""
    venue, symbol = split_instrument(order.instrument)
    if venue != VENUE:
        raise ValueError(f"instrument {order.instrument!r}: the binance broker trades {VENUE}:*")
    if not _CLIENT_ID.match(order.client_order_id):
        raise ValueError("client_order_id must be 1-36 characters of A-Z a-z 0-9 _ . : / -")
    if order.quantity <= 0:
        raise ValueError("quantity must be positive")
    params = {
        "symbol": _symbol(symbol),
        "side": "BUY" if order.side is Side.BUY else "SELL",
        "quantity": plain(order.quantity),
        "newClientOrderId": order.client_order_id,
        "newOrderRespType": "ACK",
    }
    kind = order.order_type.lower()
    if is_post_only(order):
        if kind not in ("limit", "limit_maker"):
            raise ValueError(f"a post-only order must be a limit order, got {order.order_type!r}")
        kind = "limit_maker"  # refused by the exchange instead of taking liquidity
    if kind == "market":
        params["type"] = "MARKET"
        return params
    if kind not in ("limit", "limit_maker"):
        raise ValueError(f"order_type {order.order_type!r}: use 'market', 'limit' or 'limit_maker'")
    if order.price is None or order.price <= 0:
        raise ValueError(f"order_type {order.order_type!r} needs a positive price")
    params["price"] = plain(order.price)
    if kind == "limit_maker":
        params["type"] = "LIMIT_MAKER"
        return params
    tif = _TIF.get(order.time_in_force.lower())
    if tif is None:
        raise ValueError(
            f"time_in_force {order.time_in_force!r}: Binance has no 'day' orders; "
            "use gtc, ioc or fok"
        )
    params["type"] = "LIMIT"
    params["timeInForce"] = tif
    return params


def decode_execution_report(
    report: dict[str, Any],
    ts_init: int,
    logged: set[str] | None = None,
    *,
    quote_currency: str = "USDT",
) -> list[Event]:
    """``executionReport`` -> ``OrderEvent`` (+ ``FillEvent`` on a trade).  ``[]`` if no change.

    A trade's fill is read whatever the order status.  ``PENDING_NEW`` and ``PENDING_CANCEL``
    change nothing; any other status this adapter does not map leaves the order's state as it
    is and gives a warning ``LogEvent`` with the raw value instead of the ``OrderEvent``.

    A commission in ``quote_currency`` (the account's cash) is the fill's ``fee``.  One in any
    other coin left that coin's balance, which :meth:`BinanceTestnetBroker.positions` reports as
    the ``<coin><quote_currency>`` instrument: the fill names it as ``fee_instrument`` with the
    commission as ``fee_quantity``, so the ledger holds what the account holds.  The fee's value
    is the commission times the fill price when the coin is the one bought or sold; for any
    other coin (BNB) the fill's ``fee`` is 0, the ledger prices it at its own mark of that
    holding, and a warning names the coin.

    Each warning is given once per status or coin when ``logged`` holds the warnings already
    given (it is updated)."""
    try:
        status = str(report["X"])
        state = _STATE.get(status)
        exec_type = str(report["x"])
        if state is None and exec_type != "TRADE":
            return _unmapped(status, report["c"], logged)
        symbol = str(report["s"])
        instrument = instrument_id(VENUE, symbol)
        side = Side.BUY if report["S"] == "BUY" else Side.SELL
        ts_event = int(report["T"]) * 1_000_000
        # for a cancel 'c' is the cancel's own id; 'C' is the order that was canceled
        client_id = str(report["C"] if exec_type == "CANCELED" and report.get("C") else report["c"])
        kind = str(report["o"]).lower()
        price = dec(report["p"], "p")
        out: list[Event] = []
        if exec_type == "TRADE":
            last_qty, last_price = dec(report["l"], "l"), dec(report["L"], "L")
            commission, asset = dec(report["n"], "n"), str(report.get("N") or "")
            fee, holding = Decimal(0), ""
            if commission and asset == quote_currency:
                fee = commission
            elif commission and asset:
                holding = instrument_id(VENUE, f"{asset}{quote_currency}")
                if holding == instrument:
                    fee = commission * last_price
                else:
                    out += _fee_coin(asset, holding, logged)
            out.append(
                FillEvent(
                    ts_event=ts_event,
                    ts_init=ts_init,
                    client_order_id=client_id,
                    instrument=instrument,
                    side=side,
                    price=last_price,
                    quantity=last_qty,
                    fee=fee,
                    liquidity="maker" if report["m"] else "taker",
                    trade_id=str(report["t"]),
                    fee_instrument=holding,
                    fee_quantity=commission if holding else Decimal(0),
                )
            )
        if state is None:
            return out + _unmapped(status, client_id, logged)
        reason = str(report.get("r", "NONE"))
        out.append(
            OrderEvent(
                ts_event=ts_event,
                ts_init=ts_init,
                client_order_id=client_id,
                instrument=instrument,
                state=state,
                side=side,
                quantity=dec(report["q"], "q"),
                order_type=kind,
                price=price if kind != "market" else None,
                filled=dec(report["z"], "z"),
                venue_order_id=str(report["i"]),
                reason="" if reason == "NONE" else reason,
                reason_code=_ended_as_asked(status, kind, str(report.get("f", ""))),
            )
        )
        return out
    except (KeyError, TypeError) as exc:
        raise AdapterError(f"binance executionReport malformed ({exc!r})") from None


def _ended_as_asked(status: str, kind: str, time_in_force: str) -> str:
    """``OrderEvent.reason_code`` of an execution report: ``EXPIRED_IN_MATCH`` is self-trade
    prevention, and an expired ``IOC``/``FOK`` limit order ended as its time in force asks."""
    if status == "EXPIRED_IN_MATCH":
        return SELF_TRADE
    if status == "EXPIRED" and kind == "limit" and time_in_force in ("IOC", "FOK"):
        return NO_MATCH
    return ""


def _fee_coin(asset: str, holding: str, logged: set[str] | None) -> list[Event]:
    """The warning for a commission paid in ``asset``, a coin the fill gives no price for (none
    when ``logged`` already names it)."""
    key = f"commission:{asset}"
    if logged is not None:
        if key in logged:
            return []
        logged.add(key)
    message = (
        f"commission paid in {asset}: the fill's fee is 0; the ledger takes the commission out of "
        f"its {holding} holding and prices it at its mark of {holding} (0 without one)"
    )
    return [log_event("binance-testnet", "warning", message, asset=asset)]


def _unmapped(status: str, client_id: object, logged: set[str] | None) -> list[Event]:
    """The warning for an order status :data:`_STATE` lacks (none for ``PENDING_NEW`` and
    ``PENDING_CANCEL``, nor for a status already in ``logged``)."""
    if status in _TRANSIENT or (logged is not None and status in logged):
        return []
    if logged is not None:
        logged.add(status)
    message = f"unmapped order status {status!r} (order {client_id}): its state is unchanged"
    return [log_event("binance-testnet", "warning", message, status=status)]


class BinanceTestnetBroker:
    """Binance spot testnet broker (fake funds).  Keys: BINANCE_TESTNET_API_KEY / _API_SECRET.

    ``connect`` reads the keys, syncs the clock offset and subscribes to the user data stream
    (it fails if the subscription is refused).  ``submit`` returns after Binance acknowledges the
    HTTP request; acceptance, fills and cancels arrive as events.  A refused order (filter,
    balance, bad symbol) becomes an ``OrderEvent`` ``REJECTED`` with the exchange's reason;
    authentication, clock and rate-limit errors raise ``AdapterError``.  A submit that timed out,
    met an HTTP 5xx or got a success reply that cannot be read may have reached Binance: it
    raises ``UnknownOutcome`` (not a rejection), and ``order_status`` answers the runtime's
    follow-up query.  ``restore_orders`` teaches ``cancel`` the orders of an earlier run.
    """

    info = ProviderInfo(
        name="binance-testnet",
        title="Binance spot testnet (paper trading)",
        markets=("crypto.spot",),
        data=False,
        streaming=True,
        trading=True,
        paper_trading=True,
        requires_key=True,
        free_tier="Free testnet with fake balances; keys from testnet.binance.vision",
        terms_url="https://developers.binance.com/en/docs/products/spot/testnet/TESTNET-TERMS-OF-USE",
        docs_url="https://developers.binance.com/en/docs/products/spot/testnet/general-info",
        env=("BINANCE_TESTNET_API_KEY", "BINANCE_TESTNET_API_SECRET"),
        extras=("live",),
        time_in_force=("gtc", "ioc", "fok"),
        post_only=True,
        verified=(
            "2026-11-20: request signing equals the documented example signature; the public "
            "testnet endpoints (time) and the testnet WebSocket API answer. Order placement, "
            "account reads and the user data stream were NOT run (no testnet keys available)"
        ),
        notes=(
            "orders: market, limit, limit_maker; time_in_force gtc/ioc/fok (no 'day'); "
            "a post-only order (tag post_only) is sent as LIMIT_MAKER",
            "positions() reports free+locked balances; average_price is 0 "
            "(spot keeps no cost basis)",
            "a commission in a coin (the coin bought, BNB) is taken out of that coin's holding "
            "(FillEvent.fee_instrument / fee_quantity), so the ledger matches the balances",
        ),
    )

    def __init__(
        self,
        *,
        base_url: str = "https://testnet.binance.vision",
        ws_api_url: str = "wss://ws-api.testnet.binance.vision/ws-api/v3",
        quote_currency: str = "USDT",
        recv_window_ms: int = 5000,
    ) -> None:
        if not 1 <= recv_window_ms <= 60000:
            raise ValueError("recv_window_ms must be within 1..60000")
        for url in (base_url, ws_api_url):
            parts = urlsplit(url)
            if parts.scheme not in ("https", "wss") or (parts.hostname or "") not in _TESTNET_HOSTS:
                raise ValueError(
                    f"BinanceTestnetBroker only talks to {sorted(_TESTNET_HOSTS)} over "
                    f"https/wss, not {parts.scheme}://{parts.hostname}"
                )
        self._base = base_url.rstrip("/")
        self._ws_url = ws_api_url
        self.quote_currency = quote_currency.upper()
        self._recv_window = recv_window_ms
        self._key = ""
        self._secret = ""
        self._offset_ms = 0
        self._limiter = _http.RateLimiter(10.0)
        self._queue: asyncio.Queue[Any] = asyncio.Queue()
        self._task: asyncio.Task[None] | None = None
        self._ready: asyncio.Future[None] | None = None
        self._symbols: dict[str, str] = {}  # client_order_id -> symbol
        self._unmapped: set[str] = set()  # order statuses already logged as unmapped

    # ------------------------------------------------------------------------------ signing
    def _timestamp(self) -> int:
        return int(time.time() * 1000) + self._offset_ms

    def _signed(self, method: str, path: str, params: dict[str, str]) -> Any:
        full = {**params, "recvWindow": str(self._recv_window), "timestamp": str(self._timestamp())}
        query = "&".join(f"{k}={v}" for k, v in full.items())
        full["signature"] = sign(self._secret, query)
        raw = _http.request(
            method,
            f"{self._base}{path}",
            params=full,
            headers={"X-MBX-APIKEY": self._key},
            limiter=self._limiter,
        )
        try:
            return json.loads(raw, parse_float=Decimal) if raw else None
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise _http.InvalidResponse(f"{method} {path} returned invalid JSON: {exc}") from None

    def _explain(self, exc: AdapterError) -> AdapterError:
        status, code, message = parse_error(exc)
        hints = {
            -1021: "clock out of sync; connect() measures the offset, or raise recv_window_ms",
            -1022: "signature rejected: check BINANCE_TESTNET_API_SECRET",
            -2014: "API key format invalid: check BINANCE_TESTNET_API_KEY",
            -2015: "API key, IP or permissions rejected (use testnet keys, not mainnet)",
            -1003: "rate limit exceeded; slow down",
        }
        if status in (418, 429):
            return AdapterError(f"binance testnet rate limit (HTTP {status}); back off: {message}")
        if code in hints:
            return AdapterError(f"binance testnet error {code}: {hints[code]} ({message})")
        return exc

    # ------------------------------------------------------------------------------ lifecycle
    async def connect(self) -> None:
        self._key = credential("BINANCE_TESTNET_API_KEY") or ""
        self._secret = credential("BINANCE_TESTNET_API_SECRET") or ""
        if self._task is not None:
            return
        server = await asyncio.to_thread(
            _http.get_json, f"{self._base}/api/v3/time", limiter=self._limiter
        )
        self._offset_ms = int(server["serverTime"]) - int(time.time() * 1000)
        loop = asyncio.get_running_loop()
        self._ready = loop.create_future()
        self._task = loop.create_task(self._run_user_stream())
        try:
            await asyncio.wait_for(asyncio.shield(self._ready), timeout=20)
        except TimeoutError:
            await self.close()
            raise AdapterError("binance testnet: user data stream subscription timed out") from None
        except BaseException:
            await self.close()
            raise

    async def close(self) -> None:
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self._queue.put_nowait(_CLOSED)

    # -------------------------------------------------------------------------- user stream
    async def _subscribe(self, ws: Any) -> None:
        params = {"apiKey": self._key, "timestamp": self._timestamp()}
        payload = "&".join(f"{k}={params[k]}" for k in sorted(params))
        params["signature"] = sign(self._secret, payload)
        await ws.send(
            json.dumps(
                {
                    "id": uuid.uuid4().hex,
                    "method": "userDataStream.subscribe.signature",
                    "params": params,
                }
            )
        )

    async def _run_user_stream(self) -> None:
        from vietquant.adapters._ws import RECONNECTED, stream_messages

        try:
            async for message in stream_messages(
                self._ws_url, decode=decode_decimal, on_connect=self._subscribe
            ):
                if message is RECONNECTED:
                    self._queue.put_nowait(
                        log_event(
                            "binance-testnet",
                            "warning",
                            "user data stream reconnected; events in the gap are lost, "
                            "reconcile with open_orders()",
                        )
                    )
                    continue
                self._handle(message)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if self._ready is not None and not self._ready.done():
                self._ready.set_exception(exc)
            self._queue.put_nowait(
                log_event("binance-testnet", "error", f"user stream stopped: {exc}")
            )
            self._queue.put_nowait(
                _Failure(AdapterError(f"binance-testnet: user stream stopped: {exc}"))
            )

    def _handle(self, message: Any) -> None:
        if not isinstance(message, dict):
            return
        if "status" in message and "event" not in message:  # response to our subscribe
            ready = self._ready
            if message["status"] == 200:
                if ready is not None and not ready.done():
                    ready.set_result(None)
            else:
                error = message.get("error") or {}
                failure = AdapterError(
                    "binance testnet user data stream refused: "
                    f"{error.get('code')} {error.get('msg')}"
                )
                if ready is not None and not ready.done():
                    ready.set_exception(failure)
                self._queue.put_nowait(log_event("binance-testnet", "error", str(failure)))
            return
        event = message.get("event")
        if isinstance(event, dict) and event.get("e") == "executionReport":
            reports = decode_execution_report(
                event, now_ns(), self._unmapped, quote_currency=self.quote_currency
            )
            for item in reports:
                self._queue.put_nowait(item)
        elif isinstance(event, dict) and event.get("e") == "eventStreamTerminated":
            self._queue.put_nowait(
                log_event("binance-testnet", "error", "user data stream terminated")
            )

    async def events(self) -> AsyncIterator[Event]:
        """Order, fill and log events until ``close``."""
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

    async def submit(self, order: OrderRequest) -> None:
        self._require_connected()
        params = order_params(order)
        self._symbols[order.client_order_id] = params["symbol"]
        try:
            await asyncio.to_thread(self._signed, "POST", "/api/v3/order", params)
        except AdapterError as exc:
            status, code, message = parse_error(exc)
            lost = isinstance(exc, (_http.TransportError, _http.InvalidResponse))
            if lost or code in (-1006, -1007):
                raise UnknownOutcome(
                    f"binance testnet: execution status UNKNOWN (it may have succeeded): {exc}"
                ) from None
            if status == 400 and code is not None and code not in _NOT_REJECTIONS:
                ts = now_ns()
                self._queue.put_nowait(
                    OrderEvent(
                        ts_event=ts,
                        ts_init=ts,
                        client_order_id=order.client_order_id,
                        instrument=order.instrument,
                        state=OrderState.REJECTED,
                        side=order.side,
                        quantity=order.quantity,
                        order_type=order.order_type.lower(),
                        price=order.price,
                        reason=f"{code}: {message}",
                        reason_code=(
                            WOULD_TAKE
                            if code == -2010 and message.strip() == _WOULD_TAKE_MESSAGE
                            else ""
                        ),
                    )
                )
                return
            raise self._explain(exc) from None

    async def order_status(self, order: OrderRequest) -> OrderEvent | None:
        """The venue's report of ``order`` (``GET /api/v3/order`` by ``origClientOrderId``), or
        ``None`` when the venue has no such order.  What the runtime asks after a submit whose
        outcome is unknown."""
        self._require_connected()
        symbol = self._symbols.get(order.client_order_id) or _symbol(
            split_instrument(order.instrument)[1]
        )
        try:
            row = await self._get(
                "/api/v3/order", {"symbol": symbol, "origClientOrderId": order.client_order_id}
            )
        except AdapterError as exc:
            if parse_error(exc)[1] == _ORDER_NOT_FOUND:
                return None
            raise
        event = decode_order_row(row or {}, now_ns())
        if event is None:
            raise AdapterError(f"binance testnet: order {order.client_order_id}: unknown status")
        return event

    def restore_orders(self, orders: Sequence[RestoredOrder]) -> None:
        """Remember the symbol of each order an earlier run left working, so ``cancel`` can
        address it (its reports carry their own client id and symbol)."""
        for order in orders:
            venue, symbol = split_instrument(order.instrument)
            if venue != VENUE:
                raise ValueError(
                    f"restored order {order.client_order_id}: instrument {order.instrument!r} is "
                    f"not a {VENUE} instrument"
                )
            self._symbols[order.client_order_id] = _symbol(symbol)

    async def cancel(self, client_order_id: str) -> None:
        self._require_connected()
        symbol = self._symbols.get(client_order_id)
        if symbol is None:
            raise AdapterError(
                f"cancel {client_order_id!r}: unknown order (not submitted through this broker "
                "or restored from the order journal)"
            )
        try:
            await asyncio.to_thread(
                self._signed,
                "DELETE",
                "/api/v3/order",
                {"symbol": symbol, "origClientOrderId": client_order_id},
            )
        except AdapterError as exc:
            raise self._explain(exc) from None

    async def _get(self, path: str, params: dict[str, str] | None = None) -> Any:
        try:
            return await asyncio.to_thread(self._signed, "GET", path, params or {})
        except AdapterError as exc:
            raise self._explain(exc) from None

    async def open_orders(self) -> list[OrderEvent]:
        """Current open orders as ``OrderEvent`` snapshots (use after a reconnect)."""
        self._require_connected()
        out = []
        for item in await self._get("/api/v3/openOrders"):
            event = decode_order_row(item, now_ns())
            if event is not None:
                out.append(event)
        return out

    async def _balances(self) -> tuple[int, dict[str, tuple[Decimal, Decimal]]]:
        payload = await self._get("/api/v3/account")
        try:
            balances = {
                str(b["asset"]): (dec(b["free"], "free"), dec(b["locked"], "locked"))
                for b in payload["balances"]
            }
            return int(payload["updateTime"]) * 1_000_000, balances
        except (KeyError, TypeError) as exc:
            raise AdapterError(f"account: unexpected payload ({exc!r})") from None

    async def _prices(self) -> dict[str, Decimal]:
        rows = await asyncio.to_thread(
            _http.get_json,
            f"{self._base}/api/v3/ticker/price",
            limiter=self._limiter,
            params=None,
        )
        return {str(r["symbol"]): dec(r["price"], "price") for r in rows}

    async def account(self) -> AccountEvent:
        """Quote-currency cash and equity (other assets marked at the last ``<asset><quote>``).

        Assets without a ``<asset><quote>`` market are not valued.
        """
        self._require_connected()
        ts_event, balances = await self._balances()
        free, locked = balances.get(self.quote_currency, (Decimal(0), Decimal(0)))
        equity = free + locked
        held = {a: fl[0] + fl[1] for a, fl in balances.items() if a != self.quote_currency}
        if any(held.values()):
            prices = await self._prices()
            for asset, quantity in held.items():
                price = prices.get(f"{asset}{self.quote_currency}")
                if quantity and price is not None:
                    equity += quantity * price
        return AccountEvent(
            ts_event=ts_event,
            ts_init=now_ns(),
            currency=self.quote_currency,
            cash=free + locked,
            equity=equity,
            buying_power=free,
        )

    async def positions(self) -> list[PositionEvent]:
        self._require_connected()
        ts_event, balances = await self._balances()
        return [
            PositionEvent(
                ts_event=ts_event,
                ts_init=now_ns(),
                instrument=instrument_id(VENUE, f"{asset}{self.quote_currency}"),
                quantity=free + locked,
                average_price=Decimal(0),
                settled=free,
            )
            for asset, (free, locked) in sorted(balances.items())
            if asset != self.quote_currency and free + locked > 0
        ]


__all__ = [
    "BinanceBookSync",
    "BinanceData",
    "BinanceTestnetBroker",
    "decode_execution_report",
    "decode_order_row",
    "decode_stream_message",
    "order_params",
    "parse_error",
    "sign",
]
