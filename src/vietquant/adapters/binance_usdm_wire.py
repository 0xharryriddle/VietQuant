"""Binance USDⓈ-M futures wire format: decoders, book sync and request builders (sans-IO).

Nothing here touches the network, asyncio or the clock; time is always a parameter, so every
function is deterministic and testable from fixtures.  The I/O shell is
``vietquant.adapters.binance_usdm``.  Documents this module follows (read 2026-12-08):

* general info, signing and rate limits:
  https://developers.binance.com/en/docs/products/derivatives-trading-usds-futures/general-info
* WebSocket market streams, the three routed endpoints (``/public``, ``/market``,
  ``/private``) and the local-order-book procedure:
  https://developers.binance.com/en/docs/products/derivatives-trading-usds-futures/websocket-market-streams/How-to-manage-a-local-order-book-correctly
  https://developers.binance.com/en/docs/products/derivatives-trading-usds-futures/websocket-market-streams/Important-WebSocket-Change-Notice
* user data stream events and filters:
  https://developers.binance.com/en/docs/products/derivatives-trading-usds-futures/user-data-streams
  https://developers.binance.com/en/docs/products/derivatives-trading-usds-futures/common-definition
* REST and stream payload schemas (catalog pages):
  https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/rest-api/market-data

Differences from spot (``vietquant.adapters.binance``): diffs carry ``pu`` (the previous diff's
``u``) and the first diff after a snapshot must straddle ``lastUpdateId`` (``U <= id <= u``),
``bookTicker`` has an exchange time, the trade stream is ``aggTrade`` (there is no raw ``trade``
stream), and prices of mark/index and the funding rate come from ``markPrice``.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import urllib.parse
from collections.abc import Iterable, Mapping, Sequence
from decimal import Decimal
from typing import Any

from vietquant import diagnostics as diag
from vietquant.adapters._crypto import LocalBook, dec, deltas
from vietquant.adapters.base import AdapterError, OrderRequest, is_post_only, is_reduce_only
from vietquant.core.domain import Side
from vietquant.runtime.events import (
    NO_MATCH,
    SELF_TRADE,
    WOULD_TAKE,
    AccountEvent,
    BookDelta,
    BookSnapshot,
    Event,
    FillEvent,
    FundingEvent,
    LogEvent,
    OrderEvent,
    OrderState,
    PositionEvent,
    QuoteTick,
    TradeTick,
    instrument_id,
    split_instrument,
)


def sign(secret: str, payload: str) -> str:
    """HMAC-SHA256 hex digest Binance expects as ``signature`` (same as the spot adapter's)."""
    return hmac.new(secret.encode(), payload.encode(), hashlib.sha256).hexdigest()


VENUE = "BINANCE_USDM"
CHANNELS = ("trades", "quotes", "book", "funding")
NS_PER_MS = 1_000_000
#: Funding interval used when ``fundingInfo`` does not list the symbol.  Both BTCUSDT and ETHUSDT
#: are listed there with ``fundingIntervalHours: 8`` (captured 2026-12-08); symbols that are
#: absent keep the venue default, which Binance does not state in the pages read for this module.
DEFAULT_FUNDING_INTERVAL_NS = 8 * 3600 * 1_000_000_000
#: Depth snapshot sizes ``GET /fapi/v1/depth`` accepts (docs: "Valid limits").
SNAPSHOT_LIMITS = (5, 10, 20, 50, 100, 500, 1000)
#: Futures kline intervals (docs, Kline/Candlestick Data enum).
INTERVALS = (
    "1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h", "6h", "8h", "12h", "1d", "3d", "1w",
)  # fmt: skip  # "1M" (calendar month) is not supported: its length is not fixed

_SYMBOL = re.compile(r"^[A-Z0-9]{2,20}$")
_CLIENT_ID = re.compile(r"^[.A-Z:/a-z0-9_-]{1,36}$")  # docs: newClientOrderId rule
_URL_SAFE = ":/.-_~"

_DECODE = diag.probe(__name__, "decode")
_DECODE_USER = diag.probe(__name__, "decode_user")
_BOOK_FEED = diag.probe(__name__, "book_feed")


def normalize_symbol(value: str) -> str:
    """``"btc/usdt"``, ``"BTC-USDT"`` or ``"BINANCE_USDM:BTCUSDT"`` -> ``"BTCUSDT"``."""
    text = value if isinstance(value, str) else ""
    if text.startswith(VENUE + ":"):
        text = text[len(VENUE) + 1 :]
    cleaned = text.replace("/", "").replace("-", "").upper()
    if not _SYMBOL.match(cleaned):
        raise ValueError(f"symbol {value!r} is not a Binance USD-M symbol such as 'BTCUSDT'")
    return cleaned


# ----------------------------------------------------------------------------- stream names
def stream_names(
    symbols: Sequence[str],
    channels: Sequence[str],
    *,
    depth_interval_ms: int = 100,
    funding_speed: str = "1s",
) -> tuple[list[str], list[str]]:
    """``(public_streams, market_streams)`` for ``symbols`` and ``channels``.

    ``book`` and ``quotes`` live on the ``/public`` endpoint; ``trades`` (``aggTrade``) and
    ``funding`` (``markPrice``) on ``/market`` (Important WebSocket Change Notice).
    Raises ``ValueError`` for an unknown channel or depth speed.
    """
    unknown = [c for c in channels if c not in CHANNELS]
    if unknown or not channels:
        raise ValueError(f"binance-usdm streams support {CHANNELS}; got {list(channels)}")
    if depth_interval_ms == 100:
        depth = "depth@100ms"
    elif depth_interval_ms == 500:
        depth = "depth@500ms"
    elif depth_interval_ms == 250:
        depth = "depth"  # the documented default speed has no suffix
    else:
        raise ValueError("depth_interval_ms must be 100, 250 or 500")
    if funding_speed not in ("1s", "3s"):
        raise ValueError("funding_speed must be '1s' or '3s'")
    mark = "markPrice@1s" if funding_speed == "1s" else "markPrice"
    public: list[str] = []
    market: list[str] = []
    wanted = set(channels)
    for symbol in symbols:
        low = normalize_symbol(symbol).lower()
        if "book" in wanted:
            public.append(f"{low}@{depth}")
        if "quotes" in wanted:
            public.append(f"{low}@bookTicker")
        if "trades" in wanted:
            market.append(f"{low}@aggTrade")
        if "funding" in wanted:
            market.append(f"{low}@{mark}")
    return public, market


def ws_stream_url(base: str, endpoint: str, streams: Sequence[str]) -> str:
    """``wss://host/<endpoint>/stream?streams=a/b`` (combined-stream mode, per the docs)."""
    if endpoint not in ("public", "market"):
        raise ValueError("endpoint must be 'public' or 'market'")
    return f"{base.rstrip('/')}/{endpoint}/stream?streams={'/'.join(streams)}"


# ----------------------------------------------------------------------------- order book sync
class UsdmBookSync:
    """Per-symbol diff-depth state machine implementing the futures procedure.

    Steps of "How to manage a local order book correctly": buffer diffs, fetch a REST snapshot,
    drop diffs with ``u < lastUpdateId``, require the first kept diff to straddle the snapshot
    (``U <= lastUpdateId <= u``), then require every diff's ``pu`` to equal the previous diff's
    ``u``.  One extension, implied by the ``pu`` rule: a first diff with ``pu == lastUpdateId``
    follows the snapshot with nothing missing and is accepted too.  A book that ends up crossed
    after a diff is treated as a gap as well.

    ``feed`` returns ``(deltas, status)`` with ``status`` ``"ok"``, ``"need_snapshot"`` (no
    snapshot loaded yet) or ``"gap"`` (continuity broken, state discarded; ``reason`` says why).
    After either of the last two the caller fetches a snapshot, calls ``load_snapshot`` and
    feeds the same diff again.
    """

    def __init__(self, instrument: str) -> None:
        self.instrument = instrument
        self.last_id = 0
        self.reason = ""
        self.gaps = 0
        self._state = "need_snapshot"  # -> "bridging" -> "live"
        self.book = LocalBook()

    @property
    def live(self) -> bool:
        return self._state == "live"

    def reset(self) -> None:
        self._state = "need_snapshot"
        self.last_id = 0
        self.book.clear()

    def load_snapshot(self, payload: Mapping[str, Any], ts_init: int) -> BookSnapshot:
        self.book.clear()
        try:
            for side, key in ((Side.BUY, "bids"), (Side.SELL, "asks")):
                for price, size in payload[key]:
                    self.book.set_level(side, dec(price, key), dec(size, key))
            self.last_id = int(payload["lastUpdateId"])
            ts_event = int(payload.get("T") or payload.get("E") or 0) * NS_PER_MS or ts_init
        except (KeyError, TypeError, ValueError) as exc:
            raise AdapterError(f"binance-usdm depth snapshot malformed ({exc!r})") from None
        self._state = "bridging"
        self.reason = ""
        return self.book.snapshot(self.instrument, ts_event, ts_init, self.last_id)

    def _gap(self, reason: str) -> tuple[list[BookDelta], str]:
        self._state = "need_snapshot"
        self.reason = reason
        self.gaps += 1
        diag.count(__name__, "book_gaps")
        return [], "gap"

    def feed(self, diff: Mapping[str, Any], ts_init: int) -> tuple[list[BookDelta], str]:
        if self._state == "need_snapshot":
            return [], "need_snapshot"
        with _BOOK_FEED:
            try:
                first, last, prev = int(diff["U"]), int(diff["u"]), int(diff["pu"])
            except (KeyError, TypeError, ValueError) as exc:
                raise AdapterError(f"binance-usdm depthUpdate malformed ({exc!r})") from None
            if self._state == "bridging":
                if last < self.last_id:
                    return [], "ok"  # older than the snapshot: dropped
                if not (first <= self.last_id <= last or prev == self.last_id):
                    return self._gap(
                        f"first diff after snapshot does not connect: "
                        f"U={first} u={last} pu={prev} lastUpdateId={self.last_id}"
                    )
            elif prev != self.last_id:
                return self._gap(f"pu {prev} != previous u {self.last_id} (U={first} u={last})")
            ts_event = int(diff.get("T") or diff.get("E") or 0) * NS_PER_MS or ts_init
            changes: list[tuple[Side, Decimal, Decimal]] = []
            try:
                for side, key in ((Side.BUY, "b"), (Side.SELL, "a")):
                    for price, size in diff[key]:
                        p, s = dec(price, key), dec(size, key)
                        self.book.set_level(side, p, s)
                        changes.append((side, p, s))
            except (KeyError, TypeError, ValueError) as exc:
                raise AdapterError(f"binance-usdm depthUpdate malformed ({exc!r})") from None
            self.last_id = last
            self._state = "live"
            if self.book.crossed():
                return self._gap("book crossed after a diff")
            return deltas(self.instrument, ts_event, ts_init, last, changes), "ok"


# ----------------------------------------------------------------------------- market decoding
def decode_market_message(
    data: Mapping[str, Any],
    ts_init: int,
    funding_intervals: Mapping[str, int] | None = None,
) -> list[Event]:
    """One ``aggTrade``, ``bookTicker`` or ``markPriceUpdate`` payload -> events (else ``[]``).

    ``depthUpdate`` is handled by :class:`UsdmBookSync`.  ``funding_intervals`` maps symbol to the
    funding interval in ns (:func:`parse_funding_info`); symbols not in it use
    :data:`DEFAULT_FUNDING_INTERVAL_NS`.
    """
    kind = data.get("e")
    with _DECODE:
        try:
            if kind == "aggTrade":
                return [
                    TradeTick(
                        ts_event=int(data["T"]) * NS_PER_MS,
                        ts_init=ts_init,
                        instrument=instrument_id(VENUE, str(data["s"])),
                        price=dec(data["p"], "p"),
                        size=dec(data["q"], "q"),
                        aggressor=Side.SELL if data["m"] else Side.BUY,  # m: buyer is the maker
                        trade_id=str(data["a"]),
                    )
                ]
            if kind == "bookTicker":
                return [
                    QuoteTick(
                        ts_event=int(data.get("T") or data["E"]) * NS_PER_MS,
                        ts_init=ts_init,
                        instrument=instrument_id(VENUE, str(data["s"])),
                        bid=dec(data["b"], "b"),
                        bid_size=dec(data["B"], "B"),
                        ask=dec(data["a"], "a"),
                        ask_size=dec(data["A"], "A"),
                    )
                ]
            if kind == "markPriceUpdate":
                symbol = str(data["s"])
                return [
                    FundingEvent(
                        ts_event=int(data["E"]) * NS_PER_MS,
                        ts_init=ts_init,
                        instrument=instrument_id(VENUE, symbol),
                        rate=dec(data["r"], "r"),
                        interval_ns=(funding_intervals or {}).get(
                            symbol, DEFAULT_FUNDING_INTERVAL_NS
                        ),
                        mark_price=dec(data["p"], "p"),
                        index_price=dec(data["i"], "i"),
                        next_funding_ns=int(data["T"]) * NS_PER_MS,
                        settled=False,
                    )
                ]
        except (KeyError, TypeError, ValueError) as exc:
            raise AdapterError(f"binance-usdm stream: malformed {kind} message ({exc!r})") from None
    return []


def unwrap_stream(message: Any) -> tuple[str, Mapping[str, Any]] | None:
    """``(stream_name, payload)`` of a combined-stream message; ``None`` for acks and noise."""
    if not isinstance(message, dict):
        return None
    data = message.get("data")
    if isinstance(data, dict):
        return str(message.get("stream", "")), data
    return None


# ----------------------------------------------------------------------------- REST decoding
def parse_funding_info(rows: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    """``fundingInfo`` rows -> ``{symbol: funding interval in ns}`` (``fundingIntervalHours``)."""
    out: dict[str, int] = {}
    try:
        for row in rows:
            hours = int(row["fundingIntervalHours"])
            if hours <= 0:
                raise ValueError(f"fundingIntervalHours {hours}")
            out[str(row["symbol"])] = hours * 3600 * 1_000_000_000
    except (KeyError, TypeError, ValueError) as exc:
        raise AdapterError(f"fundingInfo: unexpected payload ({exc!r})") from None
    return out


def parse_kline_row(row: Sequence[Any]) -> tuple[int, Decimal, Decimal, Decimal, Decimal, Decimal]:
    """One kline row -> ``(bar close in ms (closeTime + 1), open, high, low, close, volume)``."""
    try:
        return (
            int(row[6]) + 1,
            *(dec(row[i], f"kline[{i}]") for i in range(1, 6)),  # type: ignore[return-value]
        )
    except (IndexError, TypeError, ValueError) as exc:
        raise AdapterError(f"klines: malformed row {row!r}: {exc}") from None


def decode_funding_history(
    rows: Iterable[Mapping[str, Any]],
    ts_init: int,
    funding_intervals: Mapping[str, int] | None = None,
) -> list[FundingEvent]:
    """``GET /fapi/v1/fundingRate`` rows -> settled ``FundingEvent`` (``rateType`` Special too).

    ``ts_event`` is ``fundingTime``; ``mark_price`` is the row's ``markPrice`` (``None`` when the
    venue sends an empty string); ``next_funding_ns`` is 0 (the endpoint does not send it).
    """
    out: list[FundingEvent] = []
    try:
        for row in rows:
            symbol = str(row["symbol"])
            mark = row.get("markPrice")
            out.append(
                FundingEvent(
                    ts_event=int(row["fundingTime"]) * NS_PER_MS,
                    ts_init=ts_init,
                    instrument=instrument_id(VENUE, symbol),
                    rate=dec(row["fundingRate"], "fundingRate"),
                    interval_ns=(funding_intervals or {}).get(symbol, DEFAULT_FUNDING_INTERVAL_NS),
                    mark_price=dec(mark, "markPrice") if mark not in (None, "") else None,
                    settled=True,
                )
            )
    except (KeyError, TypeError, ValueError) as exc:
        raise AdapterError(f"fundingRate: unexpected payload ({exc!r})") from None
    return out


def parse_symbol_info(payload: Mapping[str, Any], symbol: str) -> dict[str, Any]:
    """Trading rules of ``symbol`` from an ``exchangeInfo`` payload (exact ``Decimal``).

    Uses ``PRICE_FILTER`` (tick), ``LOT_SIZE`` (step, min and max quantity), ``MARKET_LOT_SIZE``
    and ``MIN_NOTIONAL`` (``notional``) as documented in Public Endpoints Info.
    """
    sym = normalize_symbol(symbol)
    try:
        entry = next(s for s in payload["symbols"] if s["symbol"] == sym)
    except StopIteration:
        raise AdapterError(f"exchangeInfo: symbol {sym} not listed") from None
    except (KeyError, TypeError) as exc:
        raise AdapterError(f"exchangeInfo: unexpected payload ({exc!r})") from None
    try:
        filters = {f["filterType"]: f for f in entry["filters"]}
        market_lot = filters.get("MARKET_LOT_SIZE") or {}
        return {
            "symbol": entry["symbol"],
            "base": entry["baseAsset"],
            "quote": entry["quoteAsset"],
            "margin_asset": entry.get("marginAsset", entry["quoteAsset"]),
            "contract_type": entry.get("contractType", ""),
            "status": entry["status"],
            "tick_size": dec(filters["PRICE_FILTER"]["tickSize"], "tickSize"),
            "min_price": dec(filters["PRICE_FILTER"]["minPrice"], "minPrice"),
            "max_price": dec(filters["PRICE_FILTER"]["maxPrice"], "maxPrice"),
            "lot_size": dec(filters["LOT_SIZE"]["stepSize"], "stepSize"),
            "min_qty": dec(filters["LOT_SIZE"]["minQty"], "minQty"),
            "max_qty": dec(filters["LOT_SIZE"]["maxQty"], "maxQty"),
            "market_max_qty": dec(market_lot["maxQty"], "maxQty") if market_lot else None,
            "min_notional": dec(
                (filters.get("MIN_NOTIONAL") or {}).get("notional", "0"), "notional"
            ),
            "order_types": tuple(entry.get("orderTypes", ())),
            "time_in_force": tuple(entry.get("timeInForce", ())),
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise AdapterError(f"exchangeInfo {sym}: unexpected payload ({exc!r})") from None


# ----------------------------------------------------------------------------- signed requests
def encode_query(params: Mapping[str, str]) -> str:
    """``k=v&k=v`` exactly as it is signed and sent.

    Values are validated to need no percent-encoding (letters, digits and ``:/.-_~``), so the text
    that is signed equals the text on the wire however the server canonicalises it.
    """
    parts = []
    for key, value in params.items():
        text = str(value)
        if urllib.parse.quote(text, safe=_URL_SAFE) != text or not text:
            raise ValueError(f"parameter {key!r} has characters that would need percent-encoding")
        parts.append(f"{key}={text}")
    return "&".join(parts)


def signed_query(
    secret: str,
    params: Mapping[str, str],
    *,
    timestamp_ms: int,
    recv_window_ms: int = 5000,
) -> str:
    """Signed query string: ``params&recvWindow=..&timestamp=..&signature=<hex>`` (HMAC SHA256).

    The signature is the last parameter, as the docs require; ``secret`` is never returned.
    """
    query = encode_query(
        {**params, "recvWindow": str(recv_window_ms), "timestamp": str(timestamp_ms)}
    )
    return f"{query}&signature={sign(secret, query)}"


_TIF = {"gtc": "GTC", "ioc": "IOC", "fok": "FOK", "post_only": "GTX"}


def order_params(order: OrderRequest) -> dict[str, str]:
    """``POST /fapi/v1/order`` parameters for ``order``; ``ValueError`` if unsupported.

    ``market`` and ``limit`` only; ``time_in_force`` ``gtc``/``ioc``/``fok`` or ``post_only``
    (``GTX``, also for a ``gtc`` limit tagged post-only: ``base.is_post_only``); a reduce-only
    order (``base.is_reduce_only``: tag ``reduce_only`` 1/true/yes/on) sets
    ``reduceOnly=true`` (One-way Mode only, as the docs
    say).  ``client_order_id`` is ``newClientOrderId`` (``^[.A-Z:/a-z0-9_-]{1,36}$``).
    """
    venue, symbol = split_instrument(order.instrument)
    if venue != VENUE:
        raise ValueError(f"instrument {order.instrument!r}: this broker trades {VENUE}:*")
    if not _CLIENT_ID.match(order.client_order_id):
        raise ValueError("client_order_id must be 1-36 characters of A-Z a-z 0-9 _ . : / -")
    if order.quantity <= 0:
        raise ValueError("quantity must be positive")
    params = {
        "symbol": normalize_symbol(symbol),
        "side": "BUY" if order.side is Side.BUY else "SELL",
        "quantity": _plain(order.quantity),
        "newClientOrderId": order.client_order_id,
        "newOrderRespType": "ACK",
    }
    kind = order.order_type.lower()
    post_only = is_post_only(order)
    if post_only and kind != "limit":
        raise ValueError(f"a post-only order must be a limit order, got {order.order_type!r}")
    if kind == "market":
        params["type"] = "MARKET"
    elif kind == "limit":
        if order.price is None or order.price <= 0:
            raise ValueError("a limit order needs a positive price")
        tif = _TIF.get(order.time_in_force.lower())
        if tif is None:
            raise ValueError(
                f"time_in_force {order.time_in_force!r}: use gtc, ioc, fok or post_only "
                "(Binance has no 'day' orders)"
            )
        if post_only:
            if tif not in ("GTC", "GTX"):
                raise ValueError(f"a post-only order rests: time_in_force {order.time_in_force!r}")
            tif = "GTX"
        params.update({"type": "LIMIT", "price": _plain(order.price), "timeInForce": tif})
    else:
        raise ValueError(f"order_type {order.order_type!r}: use 'market' or 'limit'")
    if is_reduce_only(order):
        params["reduceOnly"] = "true"
    return params


def _plain(value: Decimal) -> str:
    return format(value, "f")


# ----------------------------------------------------------------------------- order decoding
_STATE = {
    "NEW": OrderState.ACCEPTED,
    "PARTIALLY_FILLED": OrderState.PARTIALLY_FILLED,
    "FILLED": OrderState.FILLED,
    "CANCELED": OrderState.CANCELED,
    "REJECTED": OrderState.REJECTED,
    "EXPIRED": OrderState.EXPIRED,
    "EXPIRED_IN_MATCH": OrderState.EXPIRED,
}
#: A status that changes no order state here: a cancel the exchange has not confirmed yet.
_TRANSIENT = frozenset({"PENDING_CANCEL"})
#: ``er`` expiry reasons of ``ORDER_TRADE_UPDATE`` (User Data Streams page, "Expiry Reason").
_EXPIRY = {
    "1": "expired to prevent a self trade",
    "2": "IOC order could not be filled completely, remaining quantity canceled",
    "3": "IOC order could not be filled completely to prevent a self trade",
    "4": "canceled: knocked out by a higher priority reduce-only order or a reversed position",
    "5": "expired when the account was liquidated",
    "6": "expired as GTE condition unsatisfied",
    "7": "canceled as the symbol is delisted",
    "8": "initial order expired after the stop order triggered",
    "9": "market order could not be filled completely, remaining quantity canceled",
}


def _log(ts: int, level: str, message: str, source: str, **data: object) -> LogEvent:
    return LogEvent(
        ts_event=ts,
        ts_init=ts,
        level=level,
        message=message,
        source=source,
        data={key: str(value) for key, value in data.items()},
    )


def _fee(symbol: str, asset: str | None, commission: Decimal, price: Decimal) -> Decimal | None:
    """Commission in the quote currency, or ``None`` when it is paid in an unconvertible asset."""
    if not commission or not asset:
        return Decimal(0)
    if symbol.endswith(asset):
        return commission
    if symbol.startswith(asset):
        return commission * price
    return None


def decode_order_trade_update(
    event: Mapping[str, Any], ts_init: int, logged: set[str] | None = None
) -> list[Event]:
    """``ORDER_TRADE_UPDATE`` -> ``OrderEvent`` (+ ``FillEvent`` for a ``TRADE``).

    ``x`` execution type ``AMENDMENT`` (a modified order) gives ``[]``.  A trade's fill is read
    whatever the order status.  ``PENDING_CANCEL`` changes nothing; any other status this
    adapter does not map leaves the order's state as it is and gives a warning ``LogEvent`` with
    the raw value instead of the ``OrderEvent``, once per value when ``logged`` holds the
    statuses already named (it is updated).
    ``FillEvent.fee`` is the venue's commission ``n`` converted to the quote
    currency when it is paid in the quote (or base) asset; an unconvertible commission asset (for
    example BNB) gives fee ``0`` and a warning ``LogEvent`` with the raw asset and amount.
    ``liquidity`` is ``maker`` when ``m`` is true.
    """
    try:
        o = event["o"]
        status = str(o["X"])
        state = _STATE.get(status)
        exec_type = str(o["x"])
        if exec_type == "AMENDMENT":
            return []
        ts_event = int(o.get("T") or event["T"]) * NS_PER_MS
        if state is None and exec_type != "TRADE":
            return _unmapped(status, o["c"], ts_event, logged)
        symbol = str(o["s"])
        instrument = instrument_id(VENUE, symbol)
        side = Side.BUY if o["S"] == "BUY" else Side.SELL
        client_id = str(o["c"])
        kind = str(o["o"]).lower()
        price = dec(o["p"], "p")
        out: list[Event] = []
        if exec_type == "TRADE":
            last_qty, last_price = dec(o["l"], "l"), dec(o["L"], "L")
            commission = dec(o.get("n", "0"), "n")
            asset = o.get("N")
            fee = _fee(symbol, asset, commission, last_price)
            if fee is None:
                out.append(
                    _log(
                        ts_event,
                        "warning",
                        "commission paid in an asset that cannot be converted; fee set to 0",
                        "binance-usdm",
                        asset=asset,
                        commission=commission,
                        symbol=symbol,
                    )
                )
                fee = Decimal(0)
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
                    liquidity="maker" if o["m"] else "taker",
                    trade_id=str(o["t"]),
                )
            )
        elif exec_type == "CALCULATED":
            out.append(
                _log(
                    ts_event,
                    "warning",
                    "liquidation execution",
                    "binance-usdm",
                    symbol=symbol,
                    client_order_id=client_id,
                )
            )
        if state is None:
            return out + _unmapped(status, client_id, ts_event, logged)
        expiry = str(o.get("er") or "0")
        reason = _EXPIRY.get(expiry, "") if state is OrderState.EXPIRED else ""
        out.append(
            OrderEvent(
                ts_event=ts_event,
                ts_init=ts_init,
                client_order_id=client_id,
                instrument=instrument,
                state=state,
                side=side,
                quantity=dec(o["q"], "q"),
                order_type=kind,
                price=price if kind != "market" and price != 0 else None,
                filled=dec(o["z"], "z"),
                venue_order_id=str(o["i"]),
                reason=reason,
                reason_code=(
                    _ended_as_asked(status, expiry, kind, str(o.get("f", "")))
                    if state is OrderState.EXPIRED
                    else ""
                ),
            )
        )
        return out
    except (KeyError, TypeError, ValueError) as exc:
        raise AdapterError(f"binance-usdm ORDER_TRADE_UPDATE malformed ({exc!r})") from None


def _ended_as_asked(status: str, expiry: str, kind: str, time_in_force: str) -> str:
    """``OrderEvent.reason_code`` of an expired order (expiry reason ``er``): self-trade
    prevention (``EXPIRED_IN_MATCH``, ``er`` 1 or 3), a ``GTX`` (post-only) limit order that
    would have taken liquidity, or an ``IOC``/``FOK`` limit order that ended as its time in force
    asks (``er`` 2, or none).  Other expiries (liquidation, delisting, a reduce-only knock-out,
    a market order's unfilled rest) are not marked."""
    if status == "EXPIRED_IN_MATCH" or expiry in ("1", "3"):
        return SELF_TRADE
    if kind != "limit" or expiry not in ("0", "2"):
        return ""
    if time_in_force == "GTX" and expiry == "0":
        return WOULD_TAKE
    return NO_MATCH if time_in_force in ("IOC", "FOK") else ""


def _unmapped(status: str, client_id: object, ts: int, logged: set[str] | None) -> list[Event]:
    """The warning for an order status :data:`_STATE` lacks (none for ``PENDING_CANCEL``, nor
    for a status already in ``logged``)."""
    if status in _TRANSIENT or (logged is not None and status in logged):
        return []
    if logged is not None:
        logged.add(status)
    message = f"unmapped order status {status!r} (order {client_id}): its state is unchanged"
    return [_log(ts, "warning", message, "binance-usdm", status=status)]


def decode_account_update(event: Mapping[str, Any], ts_init: int) -> list[Event]:
    """``ACCOUNT_UPDATE`` -> ``AccountEvent`` per balance and ``PositionEvent`` per position.

    The stream carries the wallet balance ``wb`` and cross wallet balance ``cw`` but no equity or
    available balance: ``AccountEvent.cash`` and ``equity`` are ``wb`` and ``buying_power`` is
    ``cw``; read ``account()`` from REST for margin equity.  ``PositionEvent.realized_pnl`` is the
    accumulated realized PnL ``cr`` (pre-fee).  A ``FUNDING_FEE`` update also gives an info
    ``LogEvent`` with the balance change ``bc``.
    """
    try:
        data = event["a"]
        ts_event = int(event.get("T") or event["E"]) * NS_PER_MS
        out: list[Event] = []
        reason = str(data.get("m", ""))
        for balance in data.get("B", ()):
            wallet = dec(balance["wb"], "wb")
            out.append(
                AccountEvent(
                    ts_event=ts_event,
                    ts_init=ts_init,
                    currency=str(balance["a"]),
                    cash=wallet,
                    equity=wallet,
                    buying_power=dec(balance.get("cw", balance["wb"]), "cw"),
                )
            )
            if reason == "FUNDING_FEE":
                out.append(
                    _log(
                        ts_event,
                        "info",
                        "funding fee",
                        "binance-usdm",
                        asset=balance["a"],
                        change=balance.get("bc", "0"),
                        symbol=data.get("S", ""),
                    )
                )
        for position in data.get("P", ()):
            amount = dec(position["pa"], "pa")
            out.append(
                PositionEvent(
                    ts_event=ts_event,
                    ts_init=ts_init,
                    instrument=instrument_id(VENUE, str(position["s"])),
                    quantity=amount,
                    average_price=dec(position["ep"], "ep"),
                    settled=amount,
                    realized_pnl=dec(position.get("cr", "0"), "cr"),
                )
            )
        return out
    except (KeyError, TypeError, ValueError) as exc:
        raise AdapterError(f"binance-usdm ACCOUNT_UPDATE malformed ({exc!r})") from None


def decode_user_event(
    message: Any, ts_init: int, logged: set[str] | None = None
) -> tuple[list[Event], bool]:
    """One user-data message -> ``(events, listen_key_expired)``.

    Handles ``ORDER_TRADE_UPDATE`` (``logged``: see :func:`decode_order_trade_update`),
    ``ACCOUNT_UPDATE``, ``MARGIN_CALL`` (warning ``LogEvent``)
    and ``listenKeyExpired`` (error ``LogEvent``, flag true).  Other events (``TRADE_LITE``,
    ``ACCOUNT_CONFIG_UPDATE``, algo and strategy updates) give ``[]``.  A combined-stream wrapper
    ``{"stream":..,"data":..}`` is unwrapped.
    """
    if isinstance(message, dict) and "data" in message and "e" not in message:
        message = message["data"]
    if not isinstance(message, dict):
        return [], False
    kind = message.get("e")
    with _DECODE_USER:
        if kind == "ORDER_TRADE_UPDATE":
            return decode_order_trade_update(message, ts_init, logged), False
        if kind == "ACCOUNT_UPDATE":
            return decode_account_update(message, ts_init), False
        if kind == "MARGIN_CALL":
            symbols = ",".join(str(p.get("s", "")) for p in message.get("p", ()))
            return [
                _log(
                    int(message.get("E", 0)) * NS_PER_MS or ts_init,
                    "warning",
                    "margin call: position risk ratio is too high",
                    "binance-usdm",
                    symbols=symbols,
                )
            ], False
        if kind == "listenKeyExpired":
            return [
                _log(
                    int(message.get("E", 0)) * NS_PER_MS or ts_init,
                    "error",
                    "listenKey expired; user data events stop until a new key is used",
                    "binance-usdm",
                )
            ], True
    return [], False


def decode_open_order(row: Mapping[str, Any], ts_init: int) -> OrderEvent | None:
    """One ``GET /fapi/v1/openOrders`` row -> ``OrderEvent`` (``None`` for unknown statuses)."""
    try:
        state = _STATE.get(str(row["status"]))
        if state is None:
            return None
        kind = str(row["type"]).lower()
        price = dec(row["price"], "price")
        return OrderEvent(
            ts_event=int(row["updateTime"]) * NS_PER_MS,
            ts_init=ts_init,
            client_order_id=str(row["clientOrderId"]),
            instrument=instrument_id(VENUE, str(row["symbol"])),
            state=state,
            side=Side.BUY if row["side"] == "BUY" else Side.SELL,
            quantity=dec(row["origQty"], "origQty"),
            order_type=kind,
            price=price if kind != "market" and price != 0 else None,
            filled=dec(row["executedQty"], "executedQty"),
            venue_order_id=str(row["orderId"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise AdapterError(f"openOrders: unexpected row ({exc!r})") from None


def decode_user_trade(row: Mapping[str, Any], ts_init: int, client_order_id: str) -> FillEvent:
    """One ``GET /fapi/v1/userTrades`` row -> ``FillEvent`` of the order ``client_order_id``.

    The REST row has no client order id (the caller maps ``orderId``); ``id`` is the trade id the
    user stream calls ``t``, so the OMS drops a trade it already booked.  The commission is
    converted as in :func:`decode_order_trade_update` (an unconvertible asset gives fee 0).
    """
    try:
        symbol = str(row["symbol"])
        price = dec(row["price"], "price")
        fee = _fee(
            symbol, row.get("commissionAsset"), dec(row.get("commission", "0"), "commission"), price
        )
        return FillEvent(
            ts_event=int(row["time"]) * NS_PER_MS,
            ts_init=ts_init,
            client_order_id=client_order_id,
            instrument=instrument_id(VENUE, symbol),
            side=Side.BUY if row["side"] == "BUY" else Side.SELL,
            price=price,
            quantity=dec(row["qty"], "qty"),
            fee=Decimal(0) if fee is None else fee,
            liquidity="maker" if row["maker"] else "taker",
            trade_id=str(row["id"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise AdapterError(f"userTrades: unexpected row ({exc!r})") from None


def decode_position_risk(rows: Iterable[Mapping[str, Any]], ts_init: int) -> list[PositionEvent]:
    """``GET /fapi/v3/positionRisk`` rows -> ``PositionEvent`` for non-zero ``positionAmt``.

    Quantity is signed (positive long, negative short).  The endpoint has no realized PnL, so
    ``realized_pnl`` is 0.
    """
    out: list[PositionEvent] = []
    try:
        for row in rows:
            amount = dec(row["positionAmt"], "positionAmt")
            if amount == 0:
                continue
            out.append(
                PositionEvent(
                    ts_event=int(row.get("updateTime") or 0) * NS_PER_MS or ts_init,
                    ts_init=ts_init,
                    instrument=instrument_id(VENUE, str(row["symbol"])),
                    quantity=amount,
                    average_price=dec(row["entryPrice"], "entryPrice"),
                    settled=amount,
                )
            )
    except (KeyError, TypeError, ValueError) as exc:
        raise AdapterError(f"positionRisk: unexpected payload ({exc!r})") from None
    return out


def decode_account(
    payload: Mapping[str, Any], ts_init: int, currency: str = "USDT"
) -> AccountEvent:
    """``GET /fapi/v3/account`` -> ``AccountEvent`` (single-asset mode, quote ``currency``).

    ``cash`` is ``totalWalletBalance``, ``equity`` is ``totalMarginBalance`` (wallet plus
    unrealized PnL), ``buying_power`` is ``availableBalance`` and ``margin_used`` is
    ``totalInitialMargin``.
    """
    try:
        stamps = [int(a["updateTime"]) for a in payload.get("assets", ()) if a.get("updateTime")]
        return AccountEvent(
            ts_event=max(stamps, default=0) * NS_PER_MS or ts_init,
            ts_init=ts_init,
            currency=currency,
            cash=dec(payload["totalWalletBalance"], "totalWalletBalance"),
            equity=dec(payload["totalMarginBalance"], "totalMarginBalance"),
            buying_power=dec(payload["availableBalance"], "availableBalance"),
            margin_used=dec(payload["totalInitialMargin"], "totalInitialMargin"),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise AdapterError(f"account: unexpected payload ({exc!r})") from None


# ----------------------------------------------------------------------------- self test
_SIGN_SECRET = "2b5eb11e18796d12d88f13dc27dbbd02c2cc51ff7059765ed9821957d82bb4d9"
_SIGN_QUERY = (
    "symbol=BTCUSDT&side=BUY&type=LIMIT&quantity=1&price=9000&timeInForce=GTC"
    "&recvWindow=5000&timestamp=1591702613943"
)
_SIGN_EXPECTED = "3c661234138461fcc7a7d8746c6558c9842d4e10870d2ecbedf7777cad694af9"


def selftest() -> list[str]:
    """Offline checks of this module's own logic; returns the problems (empty means healthy).

    Covers the documented signature example, the book-sync rules (drop, straddle, ``pu`` gap,
    crossed book), decoding of every stream and user-data message type, and order building.
    The vectors are synthetic and follow the documented field names.
    """
    problems: list[str] = []

    def check(ok: bool, message: str) -> None:
        if not ok:
            problems.append(message)

    check(sign(_SIGN_SECRET, _SIGN_QUERY) == _SIGN_EXPECTED, "signature differs from the docs")

    sync = UsdmBookSync("BINANCE_USDM:BTCUSDT")
    check(sync.feed({"U": 1, "u": 2, "pu": 0, "b": [], "a": []}, 0)[1] == "need_snapshot", "sync")
    snap = sync.load_snapshot(
        {"lastUpdateId": 100, "bids": [["10", "1"]], "asks": [["11", "1"]]}, 1
    )
    check(snap.sequence == 100 and len(snap.bids) == 1, "snapshot sequence")

    def diff(first: int, last: int, prev: int, bids: Any = (), asks: Any = ()) -> dict[str, Any]:
        return {"U": first, "u": last, "pu": prev, "T": 5, "b": list(bids), "a": list(asks)}

    check(sync.feed(diff(90, 99, 80), 1) == ([], "ok"), "diff older than the snapshot is dropped")
    events, status = sync.feed(diff(95, 101, 99, [["10", "2"]]), 1)
    check(status == "ok" and len(events) == 1 and events[0].sequence == 101, "straddling diff")
    events, status = sync.feed(diff(102, 105, 101, [["10", "0"]], [["12", "3"]]), 1)
    check(status == "ok" and len(events) == 2, "continuing diff")
    check(
        sync.book.best_bid() is None and sync.book.best_ask() == (Decimal(11), Decimal(1)), "book"
    )
    check(sync.feed(diff(107, 108, 106), 1) == ([], "gap") and "pu" in sync.reason, "pu gap")
    check(sync.feed(diff(109, 110, 108), 1)[1] == "need_snapshot", "after a gap")
    sync.load_snapshot({"lastUpdateId": 200, "bids": [["10", "1"]], "asks": [["11", "1"]]}, 1)
    check(sync.feed(diff(250, 251, 249), 1)[1] == "gap", "first diff after the snapshot")
    sync.load_snapshot({"lastUpdateId": 200, "bids": [["10", "1"]], "asks": [["11", "1"]]}, 1)
    check(sync.feed(diff(201, 202, 200), 1)[1] == "ok", "first diff with pu == lastUpdateId")
    check(sync.feed(diff(203, 204, 202, [["12", "1"]]), 1)[1] == "gap", "crossed book")

    ts = 1_600_000_000_000_000_000
    funding = {"BTCUSDT": 4 * 3600 * 1_000_000_000}
    trade = decode_market_message(
        {
            "e": "aggTrade",
            "E": 1,
            "s": "BTCUSDT",
            "a": 7,
            "p": "100.5",
            "q": "0.2",
            "T": 3,
            "m": True,
        },
        ts,
    )
    check(
        len(trade) == 1
        and isinstance(trade[0], TradeTick)
        and trade[0].aggressor is Side.SELL
        and trade[0].trade_id == "7"
        and trade[0].ts_event == 3 * NS_PER_MS,
        "aggTrade decoding",
    )
    quote = decode_market_message(
        {
            "e": "bookTicker",
            "u": 1,
            "E": 4,
            "T": 3,
            "s": "BTCUSDT",
            "b": "1",
            "B": "2",
            "a": "3",
            "A": "4",
        },
        ts,
    )
    check(
        len(quote) == 1 and isinstance(quote[0], QuoteTick) and quote[0].ts_event == 3 * NS_PER_MS,
        "bookTicker decoding",
    )
    mark = decode_market_message(
        {
            "e": "markPriceUpdate",
            "E": 9,
            "s": "BTCUSDT",
            "p": "100",
            "i": "99",
            "P": "100",
            "r": "0.0001",
            "T": 20,
        },
        ts,
        funding,
    )
    check(
        len(mark) == 1
        and isinstance(mark[0], FundingEvent)
        and mark[0].interval_ns == funding["BTCUSDT"]
        and mark[0].next_funding_ns == 20 * NS_PER_MS
        and mark[0].rate == Decimal("0.0001"),
        "markPrice decoding",
    )

    order = {
        "e": "ORDER_TRADE_UPDATE", "E": 11, "T": 10,
        "o": {
            "s": "BTCUSDT", "c": "vq-1", "S": "BUY", "o": "LIMIT", "f": "GTX", "q": "0.01",
            "p": "100",
            "x": "TRADE", "X": "PARTIALLY_FILLED", "i": 5, "l": "0.004", "z": "0.004", "L": "100",
            "N": "USDT", "n": "0.0002", "T": 10, "t": 77, "m": True,
        },
    }  # fmt: skip
    events = decode_order_trade_update(order, ts)
    check(
        len(events) == 2
        and isinstance(fill := events[0], FillEvent)
        and isinstance(update := events[1], OrderEvent)
        and fill.liquidity == "maker"
        and fill.fee == Decimal("0.0002")
        and update.state is OrderState.PARTIALLY_FILLED,
        "ORDER_TRADE_UPDATE decoding",
    )
    account = {
        "e": "ACCOUNT_UPDATE", "E": 12, "T": 11,
        "a": {
            "m": "ORDER",
            "B": [{"a": "USDT", "wb": "100.5", "cw": "90", "bc": "0"}],
            "P": [
                {"s": "BTCUSDT", "pa": "-0.5", "ep": "100", "cr": "1.5", "up": "0", "ps": "BOTH"}
            ],
        },
    }  # fmt: skip
    events = decode_account_update(account, ts)
    check(
        len(events) == 2
        and isinstance(events[0], AccountEvent)
        and isinstance(position := events[1], PositionEvent)
        and position.quantity == Decimal("-0.5"),
        "ACCOUNT_UPDATE decoding",
    )
    _, expired = decode_user_event({"e": "listenKeyExpired", "E": 1}, ts)
    check(expired, "listenKeyExpired flag")

    request = OrderRequest(
        client_order_id="vq-1",
        instrument="BINANCE_USDM:BTCUSDT",
        side=Side.SELL,
        quantity=Decimal("0.01"),
        order_type="limit",
        price=Decimal("100.10"),
        time_in_force="post_only",
        tags={"reduce_only": "1"},
    )
    expected = {
        "symbol": "BTCUSDT", "side": "SELL", "quantity": "0.01", "newClientOrderId": "vq-1",
        "newOrderRespType": "ACK", "type": "LIMIT", "price": "100.10", "timeInForce": "GTX",
        "reduceOnly": "true",
    }  # fmt: skip
    check(order_params(request) == expected, "order parameters of a post-only reduce-only order")
    query = signed_query("s", {"symbol": "BTCUSDT"}, timestamp_ms=1, recv_window_ms=5000)
    check(
        query.startswith("symbol=BTCUSDT&recvWindow=5000&timestamp=1&signature=")
        and query.rsplit("=", 1)[1] == sign("s", "symbol=BTCUSDT&recvWindow=5000&timestamp=1"),
        "signed query layout",
    )
    names = stream_names(["btcusdt"], list(CHANNELS))
    check(
        names
        == (
            ["btcusdt@depth@100ms", "btcusdt@bookTicker"],
            ["btcusdt@aggTrade", "btcusdt@markPrice@1s"],
        ),
        "stream names",
    )
    return problems


__all__ = [
    "CHANNELS",
    "DEFAULT_FUNDING_INTERVAL_NS",
    "INTERVALS",
    "SNAPSHOT_LIMITS",
    "UsdmBookSync",
    "decode_account",
    "decode_account_update",
    "decode_funding_history",
    "decode_market_message",
    "decode_open_order",
    "decode_order_trade_update",
    "decode_position_risk",
    "decode_user_event",
    "encode_query",
    "normalize_symbol",
    "order_params",
    "parse_funding_info",
    "parse_kline_row",
    "parse_symbol_info",
    "selftest",
    "sign",
    "signed_query",
    "stream_names",
    "unwrap_stream",
    "ws_stream_url",
]
