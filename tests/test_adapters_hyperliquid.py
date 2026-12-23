"""I/O shell of the Hyperliquid adapter with HTTP and websockets replaced by in-process fakes.

Responses and messages are the captured public ones of 2026-12-08 (see ``hyperliquid_support``)
or small builders that follow the documented shapes.  Nothing here touches the network and no
test uses mainnet.  Signatures are checked by recovering the signer from the posted payload, the
same check the exchange makes.
"""

from __future__ import annotations

import asyncio
import copy
import json
import time
from collections import Counter
from datetime import UTC, datetime
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import pytest
from hyperliquid_support import SDK_KEY, info, market, user

from vietquant import diagnostics as diag
from vietquant.adapters import _http, eth_sign
from vietquant.adapters import hyperliquid as hl
from vietquant.adapters import hyperliquid_wire as w
from vietquant.adapters._ws import RECONNECTED
from vietquant.adapters.base import (
    AdapterError,
    MissingCredentials,
    OrderRequest,
    RestoredOrder,
    UnknownOutcome,
)
from vietquant.core.domain import Side
from vietquant.runtime.events import (
    BookDelta,
    BookSnapshot,
    FillEvent,
    FundingEvent,
    LogEvent,
    OrderEvent,
    OrderState,
    QuoteTick,
    TradeTick,
)

INFO = info()
SIGNER = eth_sign.address_of(SDK_KEY).lower()
REAL_POST_JSON = _http.post_json  # the ``http`` fixture replaces it
ACCOUNT = "0x" + "12" * 20
NOW_MS = INFO["now_ms"]


def _run(coro: Any) -> Any:
    return asyncio.run(coro)


# ------------------------------------------------------------------------------- fakes
class FakeHttp:
    """Replaces ``_http.post_json``: ``/info`` answers from the captured fixture, ``/exchange``
    from a script, and every request is recorded."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.exchange_replies: list[Any] = []
        self.info_overrides: dict[str, Any] = {}

    def info_calls(self, kind: str) -> list[dict[str, Any]]:
        return [b for u, b in self.calls if u.endswith("/info") and b["type"] == kind]

    def exchange_calls(self) -> list[dict[str, Any]]:
        return [b for u, b in self.calls if u.endswith("/exchange")]

    def __call__(self, url: str, body: dict[str, Any], **_: Any) -> Any:
        self.calls.append((url, copy.deepcopy(body)))
        if url.endswith("/exchange"):
            reply = self.exchange_replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply
        kind = body["type"]
        if kind in self.info_overrides:
            value = self.info_overrides[kind]
            if isinstance(value, Exception):
                raise value
            return value(body) if callable(value) else value
        table = {
            "meta": INFO["meta"],
            "l2Book": INFO["l2Book"],
            "candleSnapshot": INFO["candleSnapshot"],
            "fundingHistory": INFO["fundingHistory"],
            "frontendOpenOrders": INFO["frontendOpenOrders"],
            "clearinghouseState": INFO["clearinghouseState"],
            "orderStatus": INFO["orderStatus_oid"],
            "metaAndAssetCtxs": INFO["metaAndAssetCtxs"],
            "allMids": {"BTC": "47044.5", "ETH": "1438.55"},
        }
        return copy.deepcopy(table[kind])


@pytest.fixture
def http(monkeypatch: pytest.MonkeyPatch) -> FakeHttp:
    fake = FakeHttp()
    monkeypatch.setattr(_http, "post_json", fake)
    return fake


class FakeWs:
    def __init__(self) -> None:
        self.closed = 0
        self.sent: list[str] = []

    async def close(self) -> None:
        self.closed += 1

    async def send(self, text: str) -> None:
        self.sent.append(text)


class ScriptedSockets:
    """Replaces ``_ws.stream_messages``.  Each session is a list of messages; between sessions the
    generator yields ``RECONNECTED``.  The generator ends after the last session."""

    def __init__(self, sessions: list[list[Any]]) -> None:
        self.sessions = sessions
        self.subscribed: list[list[Any]] = []
        self.sockets: list[FakeWs] = []

    def __call__(self, url: str, subscribe: Any = (), *, on_connect: Any = None, **_: Any) -> Any:
        return self._run(list(subscribe), on_connect)

    async def _run(self, subscribe: list[Any], on_connect: Any) -> Any:
        self.subscribed.append(subscribe)
        for index, session in enumerate(self.sessions):
            ws = FakeWs()
            self.sockets.append(ws)
            if on_connect is not None:
                on_connect(ws)
            if index:
                yield RECONNECTED
            for message in session:
                yield message


class LiveSocket:
    """A user-stream socket the test drives: it acknowledges the subscriptions, then yields what
    the test puts in ``queue``; ``RECONNECTED`` and ``None`` (end) are accepted."""

    def __init__(self) -> None:
        self.queue: asyncio.Queue[Any] = asyncio.Queue()
        self.subscribed: list[Any] = []
        self.sockets: list[FakeWs] = []

    def __call__(self, url: str, subscribe: Any = (), *, on_connect: Any = None, **_: Any) -> Any:
        return self._run(list(subscribe), on_connect)

    async def _run(self, subscribe: list[Any], on_connect: Any) -> Any:
        self.subscribed = subscribe
        ws = FakeWs()
        self.sockets.append(ws)
        if on_connect is not None:
            on_connect(ws)
        for sub in subscribe:
            yield {"channel": "subscriptionResponse", "data": sub}
        while True:
            item = await self.queue.get()
            if item is None:
                return
            yield item


@pytest.fixture
def keyed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HYPERLIQUID_TESTNET_PRIVATE_KEY", SDK_KEY)
    monkeypatch.delenv("HYPERLIQUID_TESTNET_ACCOUNT_ADDRESS", raising=False)
    monkeypatch.delenv("VIETQUANT_ALLOW_MAINNET", raising=False)


def _install_socket(monkeypatch: pytest.MonkeyPatch, sockets: Any) -> None:
    monkeypatch.setattr("vietquant.adapters._ws.stream_messages", sockets)


def _request(client_id: str = "c-1", **fields: Any) -> OrderRequest:
    base: dict[str, Any] = {
        "client_order_id": client_id,
        "instrument": "HYPERLIQUID:BTC",
        "side": Side.BUY,
        "quantity": Decimal("0.001"),
        "order_type": "limit",
        "price": Decimal("47000"),
        "time_in_force": "gtc",
    }
    base.update(fields)
    return OrderRequest(**base)


RESTING = {
    "status": "ok",
    "response": {"type": "order", "data": {"statuses": [{"resting": {"oid": 4242}}]}},
}


async def _drain(broker: hl.HyperliquidBroker, count: int) -> list[Any]:
    out = []
    agen = broker.events()
    for _ in range(count):
        out.append(await asyncio.wait_for(agen.__anext__(), 2))
    return out


def _pending(broker: hl.HyperliquidBroker) -> list[Any]:
    items = []
    while not broker._queue.empty():
        items.append(broker._queue.get_nowait())
    return items


# ------------------------------------------------------------------------------------ data
def test_data_provider_facts() -> None:
    facts = hl.HyperliquidData.info
    assert facts.name == "hyperliquid" and facts.markets == ("crypto.perp",)
    assert facts.data and facts.streaming and not facts.trading and not facts.requires_key
    assert hl.HyperliquidData.selftest() == []


def test_unknown_networks_and_book_sources_are_refused() -> None:
    with pytest.raises(ValueError, match="network"):
        hl.HyperliquidData(network="stagenet")
    with pytest.raises(ValueError, match="book_source"):
        hl.HyperliquidData(book_source="l3")


def test_symbol_info_rules_and_unknown_symbols(http: FakeHttp) -> None:
    data = hl.HyperliquidData()
    btc = data.symbol_info("HYPERLIQUID:BTC")
    assert (btc["asset"], btc["sz_decimals"], btc["lot_size"]) == (0, 5, Decimal("0.00001"))
    assert btc["tick_size"] == Decimal("0.1")
    data.symbol_info("ETH")
    assert len(http.info_calls("meta")) == 1  # cached
    with pytest.raises(AdapterError, match="no perpetual"):
        data.symbol_info("NOPE")
    with pytest.raises(ValueError, match="perpetual coin"):
        data.symbol_info("xyz:NVDA")


def test_rules_are_the_documented_price_and_lot_rule(http: FakeHttp) -> None:
    rules = hl.HyperliquidData().rules("BTC")
    assert rules.id == "crypto.perp.btc" and rules.lot_size == Decimal("0.00001")
    assert rules.allow_short and rules.margin == Decimal(1) / 40  # BTC max leverage 40 (capture)
    assert rules.fees.commission_bps == Decimal("4.5")  # fee tier 0 taker: 0.045%
    ok = rules.check_order(Side.BUY, Decimal("0.00123"), Decimal("47041"), None)
    assert ok is None
    assert "tick grid" in rules.check_order(Side.BUY, Decimal("0.001"), Decimal("47041.5"), None)
    assert "lot size" in rules.check_order(Side.BUY, Decimal("0.000001"), Decimal("47041"), None)
    assert rules.check_order(Side.SELL, Decimal("1"), Decimal("1234.5"), None) is None
    assert rules.check_order(Side.SELL, Decimal("1"), Decimal("1234.56"), None) is not None
    ethereum = hl.HyperliquidData().rules("ETH")  # szDecimals 4: 2 decimals under 1000
    assert ethereum.check_order(Side.BUY, Decimal("0.5"), Decimal("123.45"), None) is None
    assert ethereum.check_order(Side.BUY, Decimal("0.5"), Decimal("123.456"), None) is not None


def test_rest_book_and_funding_snapshots(http: FakeHttp) -> None:
    data = hl.HyperliquidData()
    book = data.book("BTC")
    assert isinstance(book, BookSnapshot) and len(book.bids) == 20
    assert http.info_calls("l2Book") == [{"type": "l2Book", "coin": "BTC"}]
    events = data.funding()
    assert [e.instrument for e in events] == [
        "HYPERLIQUID:BTC",
        "HYPERLIQUID:ETH",
        "HYPERLIQUID:ATOM",
    ]
    assert all(isinstance(e, FundingEvent) and not e.settled for e in events)
    assert [e.instrument for e in data.funding(["ETH"])] == ["HYPERLIQUID:ETH"]


def _utc(ms: int) -> datetime:
    return datetime.fromtimestamp(ms / 1000, UTC)


def test_bars_return_closed_candles_with_close_timestamps(
    http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(hl, "now_ns", lambda: NOW_MS * 1_000_000)
    rows = INFO["candleSnapshot"]
    start, end = _utc(rows[0]["t"] + 60_000), _utc(NOW_MS)
    table = hl.HyperliquidData().bars("BTC", "1m", start, end)
    closed = [r for r in rows if r["T"] + 1 <= NOW_MS and r["T"] + 1 >= rows[0]["t"] + 60_000]
    assert len(table) == len(closed) < len(rows)  # the forming candle is not returned
    assert table["symbol"][0] == "BTC"
    assert table["ts"][0] == _utc(rows[0]["T"] + 1)  # bar-close time, UTC
    assert table["close"][-1] == float(closed[-1]["c"])
    assert table["volume"][0] == float(rows[0]["v"])
    request = http.info_calls("candleSnapshot")[0]["req"]
    assert request["coin"] == "BTC" and request["interval"] == "1m"
    assert request["endTime"] == int(end.timestamp() * 1000)
    assert request["startTime"] == int(start.timestamp() * 1000) - 60_000


def test_bars_refuse_what_the_exchange_no_longer_has(
    http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(hl, "now_ns", lambda: NOW_MS * 1_000_000)
    data = hl.HyperliquidData()
    assert INFO["candleSnapshot_old_1m_window"] == []  # captured: 1m candles of 30-40 days ago
    http.info_overrides["candleSnapshot"] = []
    old_start, old_end = _utc(NOW_MS - 40 * 86_400_000), _utc(NOW_MS - 30 * 86_400_000)
    with pytest.raises(AdapterError, match="latest 5000"):
        data.bars("BTC", "1m", old_start, old_end)
    assert len(data.bars("BTC", "1m", old_start, old_end, allow_partial=True)) == 0
    full = [
        {"t": 1_000_000 + i * 60_000, "T": 1_000_000 + i * 60_000 + 59_999, "s": "BTC", "i": "1m",
         "o": "1", "h": "1", "l": "1", "c": "1", "v": "1", "n": 1}
        for i in range(5000)
    ]  # fmt: skip
    http.info_overrides["candleSnapshot"] = full
    start = _utc(1_000_000 - 3 * 86_400_000)
    with pytest.raises(AdapterError, match="keeps only the latest 5000"):
        data.bars("BTC", "1m", start, _utc(1_000_000 + 5000 * 60_000))
    kept = data.bars("BTC", "1m", start, _utc(1_000_000 + 5000 * 60_000), allow_partial=True)
    assert len(kept) == 5000


def test_bars_validate_interval_and_window(http: FakeHttp) -> None:
    data = hl.HyperliquidData()
    with pytest.raises(ValueError, match="interval"):
        data.bars("BTC", "2m", _utc(0), _utc(10))
    with pytest.raises(ValueError, match="timezone"):
        data.bars("BTC", "1m", datetime(2026, 1, 1), datetime(2026, 1, 2))
    with pytest.raises(ValueError, match="before"):
        data.bars("BTC", "1m", _utc(10), _utc(10))


def test_funding_history_pages_until_a_short_page(http: FakeHttp) -> None:
    hour = 3_600_000

    def page(body: dict[str, Any]) -> list[dict[str, Any]]:
        start = body["startTime"]
        count = 500 if start == 1_000 else 3
        return [
            {"coin": "BTC", "fundingRate": "0.0000125", "premium": "0", "time": start + i * hour}
            for i in range(count)
        ]

    http.info_overrides["fundingHistory"] = page
    events = hl.HyperliquidData().funding_history("BTC", _utc(1_000), _utc(10**12))
    assert len(events) == 503 and all(e.settled for e in events)
    starts = [b["startTime"] for b in http.info_calls("fundingHistory")]
    assert starts == [1_000, 1_000 + 499 * hour + 1]  # the next page starts after the last row
    assert events[0].rate == Decimal("0.0000125") and events[0].ts_event == 1_000 * 1_000_000


def test_http_429_is_explained(http: FakeHttp) -> None:
    http.info_overrides["meta"] = AdapterError("POST https://x/info failed with HTTP 429: slow")
    with pytest.raises(AdapterError, match="rate limit"):
        hl.HyperliquidData().assets()


def test_weight_limiter_waits_when_the_minute_budget_is_spent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = {"now": 100.0}
    slept: list[float] = []
    fake_time = SimpleNamespace(
        monotonic=lambda: clock["now"],
        sleep=lambda s: (slept.append(s), clock.__setitem__("now", clock["now"] + s))[0],
    )
    monkeypatch.setattr(hl, "time", fake_time)
    limiter = hl._WeightLimiter(100)
    limiter.acquire(60)
    limiter.acquire(40)
    assert slept == []
    limiter.acquire(20)  # 120 > 100 within the minute: wait for the first request to age out
    assert slept and slept[0] == pytest.approx(60.0)
    with pytest.raises(ValueError):
        hl._WeightLimiter(0)


# ------------------------------------------------------------------------------ data stream
def _messages(*channels: str) -> list[dict[str, Any]]:
    return [m for _, m in market() if m["channel"] in channels]


async def _collect(agen: Any, limit: int = 100_000) -> list[Any]:
    out = []
    async for event in agen:
        out.append(event)
        if len(out) >= limit:
            break
    return out


def test_stream_decodes_all_channels_and_subscribes_each_coin(
    http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    sockets = ScriptedSockets(
        [_messages("subscriptionResponse", "trades", "bbo", "activeAssetCtx", "l2Book")]
    )
    _install_socket(monkeypatch, sockets)
    data = hl.HyperliquidData()
    events = _run(
        _collect(data.stream(["HYPERLIQUID:BTC", "BTC"], ["trades", "quotes", "book", "funding"]))
    )
    kinds = Counter(type(e) for e in events)
    assert kinds[BookSnapshot] == 2 and kinds[QuoteTick] == 60 and kinds[FundingEvent] > 0
    assert kinds[TradeTick] > 0 and kinds[LogEvent] == 0
    assert [m["subscription"] for m in sockets.subscribed[0]] == [
        {"type": "trades", "coin": "BTC"},
        {"type": "bbo", "coin": "BTC"},
        {"type": "l2Book", "coin": "BTC"},
        {"type": "activeAssetCtx", "coin": "BTC"},
    ]  # a duplicated symbol subscribes once


def test_stream_in_l2_mode_emits_a_snapshot_then_deltas(
    http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_socket(
        monkeypatch, ScriptedSockets([_messages("subscriptionResponse", "l2", "l2Book")])
    )
    events = _run(_collect(hl.HyperliquidData(book_source="l2").stream(["BTC"], ["book"])))
    assert isinstance(events[0], BookSnapshot)
    assert all(isinstance(e, BookDelta) for e in events[1:]) and len(events) > 20


def test_stream_reconnect_logs_resets_and_fills_the_gap(
    http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = _messages("subscriptionResponse", "trades")
    trades = [m for m in rows if m["channel"] == "trades"]
    ack = next(
        m
        for m in rows
        if m["data"]["subscription"]["type"] == "trades"
        if m["channel"] == "subscriptionResponse"
    )
    fresh = copy.deepcopy(trades[0])
    fresh["data"] = [trades[1]["data"][0], copy.deepcopy(trades[1]["data"][0])]
    fresh["data"][1]["tid"] += 10**6
    sockets = ScriptedSockets([[ack, trades[0], trades[1]], [ack, fresh]])
    _install_socket(monkeypatch, sockets)
    events = _run(_collect(hl.HyperliquidData().stream(["BTC"], ["trades"])))
    logs = [e for e in events if isinstance(e, LogEvent)]
    assert len(logs) == 1 and "reconnected" in logs[0].message and logs[0].level == "warning"
    ticks = [e for e in events if isinstance(e, TradeTick)]
    ids = [t.trade_id for t in ticks]
    assert len(ids) == len(set(ids))  # nothing is delivered twice across the reconnect
    assert ids[-1] == f"{fresh['data'][1]['time']}:{fresh['data'][1]['tid']}"
    assert events.index(logs[0]) < events.index(ticks[-1])


def test_stream_closes_the_socket_when_a_book_is_crossed(
    http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    book = copy.deepcopy(_messages("l2Book")[0])
    book["data"]["levels"][1][0]["px"] = book["data"]["levels"][0][0]["px"]
    sockets = ScriptedSockets([[book]])
    _install_socket(monkeypatch, sockets)
    events = _run(_collect(hl.HyperliquidData().stream(["BTC"], ["book"])))
    assert [type(e) for e in events] == [LogEvent]
    assert sockets.sockets[0].closed == 1  # the shell reconnects to get a fresh snapshot


def test_stream_stops_instead_of_reconnecting_in_a_loop(
    http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    book = copy.deepcopy(_messages("l2Book")[0])
    book["data"]["levels"][1][0]["px"] = book["data"]["levels"][0][0]["px"]
    sockets = ScriptedSockets([[book] * 6])
    _install_socket(monkeypatch, sockets)
    with pytest.raises(AdapterError, match="consistency checks"):
        _run(_collect(hl.HyperliquidData().stream(["BTC"], ["book"])))
    assert sockets.sockets[0].closed == 4  # closed for the first four, refused the fifth


def test_stream_refuses_unknown_coins_before_subscribing(
    http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A subscription to an unknown coin makes the server drop the connection (observed)."""
    sockets = ScriptedSockets([[]])
    _install_socket(monkeypatch, sockets)
    with pytest.raises(AdapterError, match="no perpetual"):
        _run(_collect(hl.HyperliquidData().stream(["BTC", "NOPE"], ["trades"])))
    assert sockets.subscribed == []
    data = hl.HyperliquidData()
    with pytest.raises(ValueError, match="empty"):
        data.stream([], ["trades"])
    with pytest.raises(AdapterError, match="support"):
        data.stream(["BTC"], ["bars"])


def test_stream_turns_a_malformed_message_into_adapter_error(
    http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_socket(monkeypatch, ScriptedSockets([[{"channel": "bbo", "data": {"coin": "BTC"}}]]))
    with pytest.raises(AdapterError, match="malformed"):
        _run(_collect(hl.HyperliquidData().stream(["BTC"], ["quotes"])))


def test_stream_records_diagnostics(http: FakeHttp, monkeypatch: pytest.MonkeyPatch) -> None:
    diag.reset()
    diag.enable()
    try:
        _install_socket(monkeypatch, ScriptedSockets([_messages("bbo", "l2Book")]))
        _run(_collect(hl.HyperliquidData().stream(["BTC"], ["quotes", "book"])))
        snap = diag.snapshot()
    finally:
        diag.disable()
        diag.reset()
    decode = [t for t in snap["timings"] if t["operation"] == "decode"]
    assert decode and decode[0]["component"] == "vietquant.adapters.hyperliquid_wire"
    assert decode[0]["calls"] == 62 and decode[0]["errors"] == 0
    counters = {(c["component"], c["metric"]): c["value"] for c in snap["counters"]}
    assert counters[("vietquant.adapters.hyperliquid", "messages")] == 62
    gauges = {g["metric"] for g in snap["gauges"]}
    assert "feed_lag_ns" in gauges


# ----------------------------------------------------------------------------------- broker
def test_mainnet_is_gated_by_environment_and_a_notional_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("VIETQUANT_ALLOW_MAINNET", raising=False)
    with pytest.raises(AdapterError, match="VIETQUANT_ALLOW_MAINNET"):
        hl.HyperliquidBroker(network="mainnet", max_order_notional=100)
    monkeypatch.setenv("VIETQUANT_ALLOW_MAINNET", "1")
    with pytest.raises(AdapterError, match="max_order_notional"):
        hl.HyperliquidBroker(network="mainnet")
    with pytest.raises(ValueError, match="positive"):
        hl.HyperliquidBroker(network="mainnet", max_order_notional=0)
    monkeypatch.setenv("VIETQUANT_ALLOW_MAINNET", "0")
    with pytest.raises(AdapterError, match="VIETQUANT_ALLOW_MAINNET"):
        hl.HyperliquidBroker(network="mainnet", max_order_notional=100)
    monkeypatch.setenv("VIETQUANT_ALLOW_MAINNET", "1")
    broker = hl.HyperliquidBroker(network="mainnet", max_order_notional="250")
    assert broker.max_order_notional == Decimal(250) and broker.network == "mainnet"
    assert hl.HyperliquidBroker().network == "testnet"  # the default


def test_constructor_validation() -> None:
    for kwargs in (
        {"network": "moon"},
        {"vault_address": "0x12"},
        {"slippage": "0"},
        {"slippage": "1"},
        {"expires_after_ms": 0},
        {"max_order_notional": -1},
    ):
        with pytest.raises(ValueError):
            hl.HyperliquidBroker(**kwargs)


def test_connect_needs_a_valid_key_and_never_echoes_it(
    monkeypatch: pytest.MonkeyPatch, http: FakeHttp
) -> None:
    monkeypatch.delenv("HYPERLIQUID_TESTNET_PRIVATE_KEY", raising=False)
    with pytest.raises(MissingCredentials, match="HYPERLIQUID_TESTNET_PRIVATE_KEY"):
        _run(hl.HyperliquidBroker().connect())
    secret = "0x" + "ab" * 31  # 31 bytes: invalid
    monkeypatch.setenv("HYPERLIQUID_TESTNET_PRIVATE_KEY", secret)
    with pytest.raises(AdapterError, match="32-byte") as caught:
        _run(hl.HyperliquidBroker().connect())
    assert secret not in str(caught.value) and "abab" not in str(caught.value)


def test_orders_need_a_connection() -> None:
    with pytest.raises(AdapterError, match="connect"):
        _run(hl.HyperliquidBroker().submit(_request()))
    with pytest.raises(AdapterError, match="connect"):
        _run(hl.HyperliquidBroker().account())


def _connected(
    monkeypatch: pytest.MonkeyPatch, **kwargs: Any
) -> tuple[hl.HyperliquidBroker, LiveSocket]:
    live = LiveSocket()
    _install_socket(monkeypatch, live)
    return hl.HyperliquidBroker(**kwargs), live


def test_connect_loads_meta_and_subscribes_to_the_account_streams(
    keyed: None, http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    broker, live = _connected(monkeypatch)

    async def scenario() -> None:
        await broker.connect()
        await broker.connect()  # idempotent
        await broker.close()

    _run(scenario())
    assert len(http.info_calls("meta")) == 1
    assert [s["method"] for s in live.subscribed] == ["subscribe", "subscribe"]
    assert [s["subscription"] for s in live.subscribed] == [
        {"type": "orderUpdates", "user": SIGNER},
        {"type": "userFills", "user": SIGNER},
    ]
    assert SDK_KEY[2:] not in repr(broker)  # the repr shows the public account only


def test_account_address_and_vault_decide_whose_streams_are_read(
    keyed: None, http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HYPERLIQUID_TESTNET_ACCOUNT_ADDRESS", ACCOUNT.upper().replace("0X", "0x"))
    broker, live = _connected(monkeypatch)
    _run(_with(broker, lambda: None))
    assert {s["subscription"]["user"] for s in live.subscribed} == {ACCOUNT}
    vault = "0x" + "77" * 20
    broker, live = _connected(monkeypatch, vault_address=vault)
    _run(_with(broker, lambda: None))
    assert {s["subscription"]["user"] for s in live.subscribed} == {vault}


async def _with(broker: hl.HyperliquidBroker, body: Any) -> Any:
    await broker.connect()
    try:
        result = body()
        return await result if asyncio.iscoroutine(result) else result
    finally:
        await broker.close()


def test_submit_signs_the_order_and_posts_what_the_sdk_would(
    keyed: None, http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    broker, _ = _connected(monkeypatch)
    http.exchange_replies = [RESTING, RESTING]

    async def scenario() -> None:
        await broker.submit(_request("c-1"))
        await broker.submit(
            _request("c-2", side=Side.SELL, price=Decimal("47100.0"), time_in_force="post_only")
        )

    _run(_with(broker, scenario))
    first, second = http.exchange_calls()
    cloid = w.cloid_for("c-1")
    assert first["action"] == {
        "type": "order",
        "orders": [
            {"a": 0, "b": True, "p": "47000", "s": "0.001", "r": False,
             "t": {"limit": {"tif": "Gtc"}}, "c": cloid}
        ],
        "grouping": "na",
    }  # fmt: skip
    assert first["vaultAddress"] is None and first["expiresAfter"] is None
    assert second["action"]["orders"][0]["b"] is False
    assert second["action"]["orders"][0]["t"] == {"limit": {"tif": "Alo"}}
    assert second["action"]["orders"][0]["p"] == "47100"  # trailing zero dropped
    assert second["nonce"] > first["nonce"]  # strictly increasing
    for payload in (first, second):
        signer = w.recover_l1_signer(
            payload["action"], payload["nonce"], payload["signature"], mainnet=False
        )
        assert signer.lower() == SIGNER  # what the exchange recovers (testnet: source "b")
        wrong = w.recover_l1_signer(
            payload["action"], payload["nonce"], payload["signature"], mainnet=True
        )
        assert wrong.lower() != SIGNER  # a testnet signature is not valid on mainnet


def test_ioc_reduce_only_and_vault_expiry_are_signed_in(
    keyed: None, http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    vault = "0x" + "AB" * 20
    broker, _ = _connected(monkeypatch, vault_address=vault, expires_after_ms=5000)
    http.exchange_replies = [RESTING]

    async def scenario() -> None:
        await broker.submit(_request(time_in_force="ioc", tags={"reduce_only": "1"}))

    _run(_with(broker, scenario))
    (payload,) = http.exchange_calls()
    order = payload["action"]["orders"][0]
    assert order["r"] is True and order["t"] == {"limit": {"tif": "Ioc"}}
    assert payload["vaultAddress"] == vault.lower()
    assert 0 < payload["expiresAfter"] - payload["nonce"] <= 5000 + 1000
    signer = w.recover_l1_signer(
        payload["action"], payload["nonce"], payload["signature"],
        mainnet=False, vault_address=vault.lower(), expires_after=payload["expiresAfter"],
    )  # fmt: skip
    assert signer.lower() == SIGNER


@pytest.mark.parametrize(
    ("fields", "reason"),
    [
        ({"price": Decimal("47000.5")}, "significant figures"),  # BTC: integers above 10000
        ({"price": Decimal("0")}, "positive"),
        ({"price": None}, "needs a price"),
        ({"quantity": Decimal("0.000001")}, "szDecimals"),
        ({"quantity": Decimal("0")}, "positive"),
        ({"time_in_force": "day"}, "gtc"),
        ({"time_in_force": "fok"}, "gtc"),
        ({"order_type": "stop"}, "not supported"),
        ({"quantity": Decimal("1"), "price": Decimal("47000")}, "max_order_notional"),
    ],
)
def test_orders_that_break_local_rules_are_rejected_before_anything_is_signed(
    keyed: None, http: FakeHttp, monkeypatch: pytest.MonkeyPatch, fields: dict, reason: str
) -> None:
    def explode(*_: Any, **__: Any) -> Any:
        raise AssertionError("an invalid order must not be signed")

    monkeypatch.setattr(w, "sign_l1_action", explode)
    broker, _ = _connected(monkeypatch, max_order_notional=1000)
    http.exchange_replies = []

    async def scenario() -> list[Any]:
        await broker.submit(_request(**fields))
        return _pending(broker)

    (event,) = _run(_with(broker, scenario))
    assert isinstance(event, OrderEvent) and event.state is OrderState.REJECTED
    assert reason in event.reason and event.client_order_id == "c-1"
    assert http.exchange_calls() == []


def test_a_delisted_coin_and_a_foreign_instrument(
    keyed: None, http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    meta = copy.deepcopy(INFO["meta"])
    meta["universe"][2]["isDelisted"] = True  # ATOM
    http.info_overrides["meta"] = meta
    broker, _ = _connected(monkeypatch)

    async def scenario() -> list[Any]:
        await broker.submit(
            _request(instrument="HYPERLIQUID:ATOM", price=Decimal("5"), quantity=Decimal("1.5"))
        )
        return _pending(broker)

    (event,) = _run(_with(broker, scenario))
    assert event.state is OrderState.REJECTED and "delisted" in event.reason
    with pytest.raises(AdapterError, match="not a HYPERLIQUID"):
        _run(_with(broker, lambda: broker.submit(_request(instrument="BINANCE_USDM:BTCUSDT"))))
    with pytest.raises(AdapterError, match="no perpetual"):
        _run(_with(broker, lambda: broker.submit(_request(instrument="HYPERLIQUID:NOPE"))))


def test_a_per_order_exchange_error_becomes_a_rejection_with_its_text(
    keyed: None, http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    text = "Order must have minimum value of $10."
    http.exchange_replies = [
        {"status": "ok", "response": {"type": "order", "data": {"statuses": [{"error": text}]}}}
    ]
    broker, _ = _connected(monkeypatch)

    async def scenario() -> list[Any]:
        await broker.submit(_request(quantity=Decimal("0.00001")))
        return _pending(broker)

    (event,) = _run(_with(broker, scenario))
    assert event.state is OrderState.REJECTED and event.reason == text
    assert event.reason_code == ""  # a failure, counted by the kill switch's reject rate
    with pytest.raises(AdapterError, match="unknown order"):
        _run(_with(broker, lambda: broker.cancel("c-1")))  # nothing is left to cancel


@pytest.mark.parametrize(
    ("fields", "error", "code"),
    [
        ({"time_in_force": "post_only"},
         "Post only order would have immediately matched, bbo was 46999@47000", "would_take"),
        ({"time_in_force": "ioc"},
         "Order could not immediately match against any resting orders. asset=0", "no_match"),
        ({"order_type": "market", "price": None},  # sent as an IOC limit, but asked as market
         "Order could not immediately match against any resting orders. asset=0", ""),
    ],
)  # fmt: skip
def test_a_post_only_or_ioc_refusal_is_the_orders_own_answer(
    keyed: None, http: FakeHttp, monkeypatch: pytest.MonkeyPatch,
    fields: dict[str, Any], error: str, code: str,
) -> None:  # fmt: skip
    reply = {"type": "order", "data": {"statuses": [{"error": error}]}}
    http.exchange_replies = [{"status": "ok", "response": reply}]
    broker, _ = _connected(monkeypatch)

    async def scenario() -> list[Any]:
        await broker.submit(_request(**fields))
        return _pending(broker)

    (event,) = _run(_with(broker, scenario))
    assert event.state is OrderState.REJECTED and event.reason_code == code


def test_an_exchange_level_refusal_raises_with_a_hint_and_no_secret(
    keyed: None, http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    http.exchange_replies = [
        {"status": "err", "response": f"User or API Wallet {SIGNER} does not exist."}
    ]
    broker, _ = _connected(monkeypatch)
    with pytest.raises(AdapterError, match="API wallet") as caught:
        _run(_with(broker, lambda: broker.submit(_request())))
    assert SDK_KEY not in str(caught.value) and SDK_KEY[2:] not in str(caught.value)


def test_http_failures_raise_and_leave_nothing_tracked(
    keyed: None, http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    http.exchange_replies = [AdapterError("POST https://x/exchange failed with HTTP 429: slow")]
    broker, _ = _connected(monkeypatch)

    async def scenario() -> None:
        with pytest.raises(AdapterError, match="rate limit"):
            await broker.submit(_request())
        assert broker._tracked == {}

    _run(_with(broker, scenario))


def test_the_oid_of_the_response_resolves_a_fill_that_arrived_first(
    keyed: None, http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    """userFills may be delivered before ``submit`` has the oid; the fill waits, then resolves."""
    broker, live = _connected(monkeypatch)
    fill = {
        "coin": "BTC",
        "px": "47000",
        "sz": "0.001",
        "side": "B",
        "time": 5,
        "oid": 4242,
        "crossed": True,
        "fee": "0.02115",
        "tid": 31,
    }  # fmt: skip  (no cloid)

    async def scenario() -> list[Any]:
        live.queue.put_nowait(
            {"channel": "userFills", "data": {"isSnapshot": False, "user": SIGNER, "fills": [fill]}}
        )
        await asyncio.sleep(0.05)
        assert _pending(broker) == []  # parked: the order is not known yet
        http.exchange_replies = [RESTING]
        await broker.submit(_request("c-9"))
        return _pending(broker)

    (event,) = _run(_with(broker, scenario))
    assert isinstance(event, FillEvent) and event.client_order_id == "c-9"
    assert event.liquidity == "taker" and event.fee == Decimal("0.02115")


def test_order_updates_and_fills_flow_to_events_and_track_the_order(
    keyed: None, http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    broker, live = _connected(monkeypatch)
    http.exchange_replies = [RESTING]
    cloid = w.cloid_for("c-1")

    def update(status: str, sz: str) -> dict[str, Any]:
        return {
            "channel": "orderUpdates",
            "data": [
                {"order": {"coin": "BTC", "side": "B", "limitPx": "47000.0", "sz": sz, "oid": 4242,
                           "timestamp": 10, "origSz": "0.001", "cloid": cloid},
                 "status": status, "statusTimestamp": 11}
            ],
        }  # fmt: skip

    async def scenario() -> list[Any]:
        await broker.submit(_request("c-1"))
        for message in (update("open", "0.001"), update("open", "0.0004"), update("filled", "0.0")):
            live.queue.put_nowait(message)
        events = await _drain(broker, 3)
        assert broker._tracked == {}  # the terminal state forgets the order
        return events

    events = _run(_with(broker, scenario))
    assert [e.state for e in events] == [
        OrderState.ACCEPTED,
        OrderState.PARTIALLY_FILLED,
        OrderState.FILLED,
    ]
    assert all(e.client_order_id == "c-1" and e.venue_order_id == "4242" for e in events)
    assert events[1].filled == Decimal("0.0006")


def test_cancel_posts_cancel_by_cloid_and_reports_failures(
    keyed: None, http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    broker, _ = _connected(monkeypatch)
    success = {"status": "ok", "response": {"type": "cancel", "data": {"statuses": ["success"]}}}
    failure = {"status": "ok", "response": {"type": "cancel", "data": {"statuses": [
        {"error": "Order was never placed, already canceled, or filled."}]}}}  # fmt: skip
    http.exchange_replies = [RESTING, success, RESTING, failure]

    async def scenario() -> None:
        await broker.submit(_request("c-1"))
        await broker.cancel("c-1")
        await broker.submit(_request("c-2"))
        with pytest.raises(AdapterError, match="never placed"):
            await broker.cancel("c-2")
        with pytest.raises(AdapterError, match="unknown order"):
            await broker.cancel("never-sent")

    _run(_with(broker, scenario))
    cancel = http.exchange_calls()[1]
    assert cancel["action"] == {
        "type": "cancelByCloid",
        "cancels": [{"asset": 0, "cloid": w.cloid_for("c-1")}],
    }
    signer = w.recover_l1_signer(
        cancel["action"], cancel["nonce"], cancel["signature"], mainnet=False
    )
    assert signer.lower() == SIGNER


def test_cancel_all_cancels_what_the_exchange_lists(
    keyed: None, http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = copy.deepcopy(INFO["frontendOpenOrders"]) * 2
    rows[1] = {**rows[1], "coin": "ETH", "oid": 99}
    http.info_overrides["frontendOpenOrders"] = rows
    done = {
        "status": "ok",
        "response": {"type": "cancel", "data": {"statuses": ["success", "success"]}},
    }
    one = {"status": "ok", "response": {"type": "cancel", "data": {"statuses": ["success"]}}}
    http.exchange_replies = [done, one]
    broker, _ = _connected(monkeypatch)

    async def scenario() -> None:
        await broker.cancel_all()
        await broker.cancel_all("HYPERLIQUID:ETH")

    _run(_with(broker, scenario))
    everything, only_eth = http.exchange_calls()
    assert everything["action"] == {
        "type": "cancel",
        "cancels": [{"a": 0, "o": rows[0]["oid"]}, {"a": 1, "o": 99}],
    }
    assert only_eth["action"]["cancels"] == [{"a": 1, "o": 99}]


def _cancel_reply(statuses: list[Any]) -> dict[str, Any]:
    return {"status": "ok", "response": {"type": "cancel", "data": {"statuses": statuses}}}


def _many_open_orders(count: int) -> list[dict[str, Any]]:
    return [{**INFO["frontendOpenOrders"][0], "oid": 1000 + i} for i in range(count)]


GONE = "Order was never placed, already canceled, or filled."


def test_cancel_all_sends_every_batch_and_ignores_orders_already_gone(
    keyed: None, http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    http.info_overrides["frontendOpenOrders"] = _many_open_orders(150)
    http.exchange_replies = [
        _cancel_reply([{"error": GONE}] + ["success"] * 99),
        _cancel_reply(["success"] * 50),
    ]
    broker, _ = _connected(monkeypatch)
    _run(_with(broker, lambda: broker.cancel_all()))  # no error: the order was already gone
    assert [len(c["action"]["cancels"]) for c in http.exchange_calls()] == [100, 50]


def test_cancel_all_keeps_going_after_a_failing_batch_and_reports_the_count_once(
    keyed: None, http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    http.info_overrides["frontendOpenOrders"] = _many_open_orders(250)
    http.exchange_replies = [
        _cancel_reply([{"error": "Cannot cancel trigger orders with fast"}] + ["success"] * 99),
        AdapterError("POST https://x/exchange failed with HTTP 500: boom"),
        _cancel_reply(["success"] * 50),
    ]
    broker, _ = _connected(monkeypatch)
    with pytest.raises(AdapterError, match=r"101 of 250 cancels failed") as caught:
        _run(_with(broker, lambda: broker.cancel_all()))
    assert "fast" in str(caught.value)
    assert [len(c["action"]["cancels"]) for c in http.exchange_calls()] == [100, 100, 50]


def test_cancel_all_with_nothing_open_sends_nothing(
    keyed: None, http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    http.info_overrides["frontendOpenOrders"] = []
    broker, _ = _connected(monkeypatch)
    _run(_with(broker, lambda: broker.cancel_all()))
    assert http.exchange_calls() == []


def test_open_orders_account_and_positions_come_from_the_exchange(
    keyed: None, http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    broker, _ = _connected(monkeypatch)

    async def scenario() -> tuple[Any, Any, Any]:
        return await broker.open_orders(), await broker.account(), await broker.positions()

    orders, account, positions = _run(_with(broker, scenario))
    raw = INFO["frontendOpenOrders"][0]
    assert [o.venue_order_id for o in orders] == [str(raw["oid"])]
    assert orders[0].client_order_id == raw["cloid"]
    assert account.equity == Decimal(INFO["clearinghouseState"]["marginSummary"]["accountValue"])
    assert positions[0].quantity < 0
    queried = {
        b["user"] for k in ("frontendOpenOrders", "clearinghouseState") for b in http.info_calls(k)
    }
    assert queried == {SIGNER}  # reconciliation reads the account, not the agent key's own state


def test_open_orders_teach_cancel_about_orders_of_earlier_runs(
    keyed: None, http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    broker, _ = _connected(monkeypatch)
    success = {"status": "ok", "response": {"type": "cancel", "data": {"statuses": ["success"]}}}
    http.exchange_replies = [success]
    cloid = INFO["frontendOpenOrders"][0]["cloid"]

    async def scenario() -> None:
        await broker.open_orders()
        await broker.cancel(cloid)  # the client id of an order we did not place is its cloid

    _run(_with(broker, scenario))
    assert http.exchange_calls()[0]["action"]["cancels"] == [{"asset": 0, "cloid": cloid}]


def test_a_market_order_is_an_ioc_limit_beyond_the_mid_price(
    keyed: None, http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    broker, _ = _connected(monkeypatch, slippage="0.01")
    http.exchange_replies = [RESTING, RESTING]

    async def scenario() -> None:
        await broker.submit(_request("m-1", order_type="market", price=None))
        await broker.submit(_request("m-2", order_type="market", price=None, side=Side.SELL))

    _run(_with(broker, scenario))
    buy, sell = (c["action"]["orders"][0] for c in http.exchange_calls())
    assert buy["t"] == {"limit": {"tif": "Ioc"}} and sell["t"] == {"limit": {"tif": "Ioc"}}
    assert Decimal(buy["p"]) == Decimal("47515")  # 47044.5 * 1.01 = 47514.945 -> 5 figures
    assert Decimal(sell["p"]) == Decimal("46574")  # 47044.5 * 0.99 = 46574.055
    assert w.price_error(Decimal(buy["p"]), 5) is None


def test_the_notional_cap_also_covers_market_orders(
    keyed: None, http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    broker, _ = _connected(monkeypatch, max_order_notional=40)

    async def scenario() -> list[Any]:
        await broker.submit(_request(order_type="market", price=None))  # 0.001 * ~49000 > 40
        return _pending(broker)

    (event,) = _run(_with(broker, scenario))
    assert event.state is OrderState.REJECTED and "max_order_notional" in event.reason
    assert http.exchange_calls() == []


@pytest.mark.parametrize(
    ("tags", "expected"),
    [
        ({"reduce_only": "1"}, True),
        ({"reduce_only": "TRUE"}, True),
        ({"reduce_only": " Yes "}, True),
        ({"reduce_only": "on"}, True),
        ({"reduce_only": "0"}, False),
        ({"reduce_only": ""}, False),
        ({}, False),
    ],
)
def test_reduce_only_is_read_through_the_shared_helper(
    keyed: None,
    http: FakeHttp,
    monkeypatch: pytest.MonkeyPatch,
    tags: dict[str, str],
    expected: bool,
) -> None:
    broker, _ = _connected(monkeypatch)
    http.exchange_replies = [RESTING]
    _run(_with(broker, lambda: broker.submit(_request(tags=tags))))
    assert http.exchange_calls()[0]["action"]["orders"][0]["r"] is expected


MID = Decimal("47044.5")  # allMids of the fake


@pytest.mark.parametrize(
    ("fields", "sent"),
    [
        # a sell far below the market fills against the bids: valued at the mid, not its limit
        ({"side": Side.SELL, "quantity": Decimal("1"), "price": Decimal("4500")}, False),
        # a market sell is valued at least at the mid (0.11 * 47044.5 = 5174.9 > 5000)
        (
            {"side": Side.SELL, "quantity": Decimal("0.11"), "order_type": "market", "price": None},
            False,
        ),
        # a reduce-only buy priced far below the market too
        ({"quantity": Decimal("1"), "price": Decimal("4500"), "tags": {"reduce_only": "1"}}, False),
        # unchanged cases: a buy at its own limit, a sell above the mid at its limit
        ({"quantity": Decimal("0.1"), "price": Decimal("47000")}, True),
        ({"side": Side.SELL, "quantity": Decimal("0.1"), "price": Decimal("47100")}, True),
    ],
)
def test_the_notional_cap_values_an_order_at_its_worst_price(
    keyed: None, http: FakeHttp, monkeypatch: pytest.MonkeyPatch, fields: dict, sent: bool
) -> None:
    http.exchange_replies = [RESTING]
    broker, _ = _connected(monkeypatch, max_order_notional=5000)

    async def scenario() -> list[Any]:
        await broker.submit(_request(**fields))
        return _pending(broker)

    events = _run(_with(broker, scenario))
    assert bool(http.exchange_calls()) is sent
    if not sent:
        (event,) = events
        assert event.state is OrderState.REJECTED and "max_order_notional" in event.reason


def test_the_cap_refuses_a_sell_when_no_market_price_is_known(
    keyed: None, http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    http.info_overrides["allMids"] = {"ETH": "1438.55"}  # no BTC
    broker, _ = _connected(monkeypatch, max_order_notional=5000)

    async def scenario() -> list[Any]:
        await broker.submit(
            _request(side=Side.SELL, quantity=Decimal("0.01"), price=Decimal("4500"))
        )
        return _pending(broker)

    (event,) = _run(_with(broker, scenario))
    assert event.state is OrderState.REJECTED and "without a market price" in event.reason
    assert http.exchange_calls() == []


def test_without_a_cap_a_limit_sell_needs_no_market_price(
    keyed: None, http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    http.exchange_replies = [RESTING]
    broker, _ = _connected(monkeypatch)
    _run(_with(broker, lambda: broker.submit(_request(side=Side.SELL))))
    assert http.info_calls("allMids") == [] and len(http.exchange_calls()) == 1


def test_schedule_cancel_posts_a_signed_dead_man_switch(
    keyed: None, http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    ok = {"status": "ok", "response": {"type": "default"}}
    http.exchange_replies = [ok, ok]
    broker, _ = _connected(monkeypatch)

    async def scenario() -> None:
        await broker.schedule_cancel(1_800_000_000_000)
        await broker.schedule_cancel(None)

    _run(_with(broker, scenario))
    armed, cleared = http.exchange_calls()
    assert armed["action"] == {"type": "scheduleCancel", "time": 1_800_000_000_000}
    assert cleared["action"] == {"type": "scheduleCancel"}


def test_reconnect_logs_resyncs_orders_and_replays_missed_fills(
    keyed: None, http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After a reconnect: a warning, fills replayed from the snapshot (unseen ones only), and the
    status of each tracked order re-read, emitting what changed while the socket was down."""
    broker, live = _connected(monkeypatch)
    http.exchange_replies = [RESTING]
    cloid = w.cloid_for("c-1")
    filled = copy.deepcopy(INFO["orderStatus_oid"])
    filled["order"]["order"]["cloid"] = cloid
    http.info_overrides["orderStatus"] = filled
    fill = {"coin": "BTC", "px": "47098", "sz": "0.001", "side": "B", "time": 5, "oid": 4242,
            "crossed": False, "fee": "-0.001", "tid": 501, "cloid": cloid}  # fmt: skip

    def fills(snapshot: bool, rows: list[dict]) -> dict[str, Any]:
        return {
            "channel": "userFills",
            "data": {"isSnapshot": snapshot, "user": SIGNER, "fills": rows},
        }

    async def scenario() -> list[Any]:
        await broker.submit(_request("c-1"))
        live.queue.put_nowait(fills(True, []))  # first connection: history, empty
        live.queue.put_nowait(RECONNECTED)
        live.queue.put_nowait(fills(True, [fill]))  # the fill that happened in the gap
        return await _drain(broker, 3)

    events = _run(_with(broker, scenario))
    kinds = [type(e) for e in events]
    assert kinds[0] is LogEvent and "reconnected" in events[0].message
    assert OrderEvent in kinds and FillEvent in kinds
    order = next(e for e in events if isinstance(e, OrderEvent))
    assert order.state is OrderState.FILLED and order.client_order_id == "c-1"
    got = next(e for e in events if isinstance(e, FillEvent))
    assert (
        got.client_order_id == "c-1" and got.liquidity == "maker" and got.fee == Decimal("-0.001")
    )
    status = http.info_calls("orderStatus")[0]
    assert status["oid"] == cloid and status["user"] == SIGNER  # asked by cloid, for the account


def test_reconnect_reports_an_order_the_exchange_does_not_know(
    keyed: None, http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    broker, live = _connected(monkeypatch)
    http.exchange_replies = [RESTING]
    http.info_overrides["orderStatus"] = INFO["orderStatus_unknown"]

    async def scenario() -> list[Any]:
        await broker.submit(_request("c-1"))
        live.queue.put_nowait(RECONNECTED)
        return await _drain(broker, 2)

    events = _run(_with(broker, scenario))
    assert all(isinstance(e, LogEvent) for e in events)
    assert "c-1" in events[1].message and "unknown" in events[1].message


def test_a_malformed_user_message_is_logged_not_fatal(
    keyed: None, http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    broker, live = _connected(monkeypatch)

    async def scenario() -> list[Any]:
        live.queue.put_nowait({"channel": "orderUpdates", "data": [{"order": {}}]})
        live.queue.put_nowait({"channel": "error", "data": "Already subscribed"})
        return await _drain(broker, 2)

    events = _run(_with(broker, scenario))
    assert [e.level for e in events] == ["error", "error"]


def test_the_captured_account_stream_decodes_end_to_end(
    keyed: None, http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    messages = [m for _, m in user() if m["channel"] in ("orderUpdates", "userFills")]
    orders = sum(len(m["data"]) for m in messages if m["channel"] == "orderUpdates")
    streamed = {
        f["tid"]
        for m in messages
        if m["channel"] == "userFills" and not m["data"].get("isSnapshot")
        for f in m["data"]["fills"]
    }
    snapshot_tids = {
        f["tid"]
        for m in messages
        if m["channel"] == "userFills" and m["data"].get("isSnapshot")
        for f in m["data"]["fills"]
    }
    broker, live = _connected(monkeypatch)

    async def scenario() -> list[Any]:
        for message in messages:
            live.queue.put_nowait(message)
        return await _drain(broker, orders + len(streamed - snapshot_tids))

    events = _run(_with(broker, scenario))
    assert sum(isinstance(e, OrderEvent) for e in events) == orders
    fills = [e for e in events if isinstance(e, FillEvent)]
    assert {f.trade_id for f in fills} == {str(t) for t in streamed - snapshot_tids}
    assert not {f.trade_id for f in fills} & {str(t) for t in snapshot_tids}  # history is skipped
    order_states = {e.state for e in events if isinstance(e, OrderEvent)}
    assert order_states >= {OrderState.ACCEPTED, OrderState.CANCELED, OrderState.REJECTED}


def test_close_ends_the_event_stream(
    keyed: None, http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    broker, _ = _connected(monkeypatch)

    async def scenario() -> list[Any]:
        await broker.connect()
        await broker.close()
        return [e async for e in broker.events()]

    assert _run(scenario()) == []


def test_submit_records_latency_rejects_and_counters(
    keyed: None, http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    diag.reset()
    diag.enable()
    try:
        broker, _ = _connected(monkeypatch)
        http.exchange_replies = [RESTING]

        async def scenario() -> None:
            await broker.submit(_request("ok"))
            await broker.submit(_request("bad", price=Decimal("1.2345678")))

        _run(_with(broker, scenario))
        snap = diag.snapshot()
    finally:
        diag.disable()
        diag.reset()
    submit = next(t for t in snap["timings"] if t["operation"] == "submit")
    assert submit["component"] == "vietquant.adapters.hyperliquid" and submit["calls"] == 1
    counters = {c["metric"]: c["value"] for c in snap["counters"]}
    assert counters["orders_submitted"] == 1 and counters["rejects"] == 1
    sign = next(t for t in snap["timings"] if t["operation"] == "sign")
    assert sign["component"] == "vietquant.adapters.hyperliquid_wire" and sign["calls"] == 1


def test_selftests_are_clean() -> None:
    assert hl.HyperliquidBroker.selftest() == []
    assert hl.HyperliquidData.selftest() == []
    assert json.dumps(hl.HyperliquidBroker.info.env).count("PRIVATE_KEY") == 1


# ============================================================ live safety (RT-3/4/5/11/12)
class StoppingSocket(LiveSocket):
    """A user-stream socket that acknowledges the subscriptions and then fails."""

    async def _run(self, subscribe: list[Any], on_connect: Any) -> Any:
        ws = FakeWs()
        self.sockets.append(ws)
        if on_connect is not None:
            on_connect(ws)
        for sub in subscribe:
            yield {"channel": "subscriptionResponse", "data": sub}
        await asyncio.sleep(0.01)
        raise RuntimeError("socket gave up")


def test_a_submit_with_an_unknown_outcome_keeps_the_order_tracked(
    keyed: None, http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vietquant.adapters.base import UnknownOutcome

    ok = {"status": "ok", "response": {"type": "cancel", "data": {"statuses": ["success"]}}}
    http.exchange_replies = [
        _http.TransportError("POST https://x/exchange failed: timed out"),
        _http.TransportError("POST https://x/exchange failed with HTTP 502: bad gateway"),
        {"status": "ok", "response": {"type": "order"}},  # a reply nobody can read
        ok,
    ]
    broker, _ = _connected(monkeypatch)

    async def scenario() -> None:
        for cid in ("c-1", "c-2", "c-3"):
            with pytest.raises(UnknownOutcome):
                await broker.submit(_request(cid))
        assert set(broker._tracked) == {"c-1", "c-2", "c-3"}
        await broker.cancel("c-1")  # still addressable: no "unknown order"

    _run(_with(broker, scenario))
    assert http.exchange_calls()[-1]["action"]["cancels"] == [
        {"asset": 0, "cloid": w.cloid_for("c-1")}
    ]


def test_a_definite_refusal_untracks_the_order(
    keyed: None, http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    http.exchange_replies = [
        AdapterError("POST https://x/exchange failed with HTTP 400: bad"),
        {"status": "err", "response": "User or API Wallet 0x0 does not exist."},
    ]
    broker, _ = _connected(monkeypatch)

    async def scenario() -> None:
        for cid in ("c-1", "c-2"):
            with pytest.raises(AdapterError):
                await broker.submit(_request(cid))
        assert broker._tracked == {}
        assert broker._index.resolve(w.cloid_for("c-1"), None) == "c-1"  # kept for a late report

    _run(_with(broker, scenario))


def test_order_status_by_cloid_reports_the_order_or_none(
    keyed: None, http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    broker, _ = _connected(monkeypatch)
    cloid = w.cloid_for("c-1")
    filled = copy.deepcopy(INFO["orderStatus_oid"])
    filled["order"]["order"]["cloid"] = cloid

    async def scenario() -> tuple[Any, Any]:
        http.info_overrides["orderStatus"] = filled
        found = await broker.order_status(_request("c-1"))
        http.info_overrides["orderStatus"] = INFO["orderStatus_unknown"]
        missing = await broker.order_status(_request("c-1"))
        return found, missing

    found, missing = _run(_with(broker, scenario))
    assert found.client_order_id == "c-1" and found.state is OrderState.FILLED
    assert missing is None
    assert {c["oid"] for c in http.info_calls("orderStatus")} == {cloid}


def test_a_stream_that_stops_makes_events_raise(
    keyed: None, http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_socket(monkeypatch, StoppingSocket())
    broker = hl.HyperliquidBroker()

    async def scenario() -> list[Any]:
        seen = []
        with pytest.raises(AdapterError, match="user stream stopped: socket gave up"):
            async for event in broker.events():
                seen.append(event)
        return seen

    seen = _run(_with(broker, scenario))
    assert any(isinstance(e, LogEvent) and "stopped" in e.message for e in seen)


def test_the_reconnect_marker_is_machine_readable(
    keyed: None, http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    broker, live = _connected(monkeypatch)

    async def scenario() -> Any:
        live.queue.put_nowait(RECONNECTED)
        return (await _drain(broker, 1))[0]

    marker = _run(_with(broker, scenario))
    assert isinstance(marker, LogEvent) and marker.data["state"] == "reconnected"


def test_sells_and_market_orders_share_one_mid_price_request(
    keyed: None, http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    http.exchange_replies = [RESTING, RESTING, RESTING]
    broker, _ = _connected(monkeypatch, max_order_notional=5000)

    async def scenario() -> None:
        await broker.submit(
            _request("s-1", side=Side.SELL, price=Decimal("47100"), quantity=Decimal("0.01"))
        )
        await broker.submit(
            _request("s-2", side=Side.SELL, price=Decimal("47200"), quantity=Decimal("0.01"))
        )
        await broker.submit(
            _request("m-1", order_type="market", price=None, quantity=Decimal("0.01"))
        )

    _run(_with(broker, scenario))
    assert len(http.exchange_calls()) == 3 and len(http.info_calls("allMids")) == 1


def test_the_mid_price_cache_expires(
    keyed: None, http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    http.exchange_replies = [RESTING, RESTING]
    broker, _ = _connected(monkeypatch, max_order_notional=5000, mid_ttl_s=0.0)

    async def scenario() -> None:
        for cid in ("s-1", "s-2"):
            await broker.submit(
                _request(cid, side=Side.SELL, price=Decimal("47100"), quantity=Decimal("0.01"))
            )

    _run(_with(broker, scenario))
    assert len(http.info_calls("allMids")) == 2
    with pytest.raises(ValueError, match="mid_ttl_s"):
        hl.HyperliquidBroker(mid_ttl_s=-1)


def test_dead_man_arms_a_deadline_ahead_and_clears_it(
    keyed: None, http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    ok = {"status": "ok", "response": {"type": "default"}}
    http.exchange_replies = [ok, ok, ok]
    broker, _ = _connected(monkeypatch)

    async def scenario() -> None:
        with pytest.raises(ValueError, match="at least"):
            await broker.dead_man(5)
        before = int(time.time() * 1000)
        await broker.dead_man(60, ["HYPERLIQUID:BTC"])
        await broker.dead_man(60)  # the heartbeat moves the deadline forward
        await broker.dead_man(None)
        assert before + 59_000 <= armed_time() <= int(time.time() * 1000) + 61_000

    def armed_time() -> int:
        return http.exchange_calls()[0]["action"]["time"]

    _run(_with(broker, scenario))
    first, second, cleared = http.exchange_calls()
    assert (
        first["action"]["type"] == "scheduleCancel"
        and second["action"]["time"] >= first["action"]["time"]
    )
    assert cleared["action"] == {"type": "scheduleCancel"}


def test_the_order_index_forgets_old_orders_but_keeps_recent_ones_for_late_fills() -> None:
    index = w.OrderIndex(keep=3)
    for i in range(10):
        cid = f"c-{i}"
        cloid = index.register(cid)
        index.bind_oid(1000 + i, cid)
        assert index.resolve(cloid, None) == cid
        index.retire(cid)
    assert index.size == 6  # three orders x (cloid, oid)
    assert index.resolve(w.cloid_for("c-9"), None) == "c-9"  # a late fill still resolves
    assert index.resolve(None, 1008) == "c-8"
    assert index.resolve(w.cloid_for("c-0"), 1000) is None  # forgotten
    # a never-retired (open) order is never forgotten
    open_cloid = index.register("open")
    for i in range(10, 20):
        index.register(f"d-{i}")
        index.retire(f"d-{i}")
    assert index.resolve(open_cloid, None) == "open"


@pytest.mark.parametrize(
    ("network", "urls", "message"),
    [
        ("testnet", {"base_url": "https://api.hyperliquid.xyz"}, "is the mainnet host"),
        ("testnet", {"ws_url": "wss://api.hyperliquid.xyz/ws"}, "is the mainnet host"),
        ("testnet", {"base_url": "https://127.0.0.1:8443"}, "not the testnet host"),
        ("testnet", {"base_url": "http://api.hyperliquid-testnet.xyz"}, "https"),
        ("mainnet", {"base_url": "https://api.hyperliquid-testnet.xyz"}, "is the testnet host"),
        ("mainnet", {"ws_url": "wss://api.hyperliquid-testnet.xyz/ws"}, "is the testnet host"),
    ],
)
def test_hosts_that_disagree_with_the_network_are_refused(
    monkeypatch: pytest.MonkeyPatch, network: str, urls: dict[str, str], message: str
) -> None:
    monkeypatch.setenv("VIETQUANT_ALLOW_MAINNET", "1")  # only the hosts can refuse
    with pytest.raises(ValueError, match=message):
        hl.HyperliquidBroker(network=network, max_order_notional=100, **urls)


def test_only_a_testnet_broker_declares_paper_trading_and_mainnet_takes_a_local_tls_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VIETQUANT_ALLOW_MAINNET", "1")
    local = hl.HyperliquidBroker(
        network="mainnet",
        max_order_notional=100,
        base_url="https://127.0.0.1:8443",
        ws_url="wss://127.0.0.1:8443/ws",
    )
    assert local._api.base == "https://127.0.0.1:8443" and not local.info.paper_trading
    assert hl.HyperliquidBroker().info.paper_trading  # testnet, the default
    assert hl.HyperliquidBroker.info.paper_trading  # what `vietquant providers` shows


def test_a_market_order_whose_mid_cannot_be_read_is_refused_unsent(
    keyed: None, http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    http.info_overrides["allMids"] = _http.TransportError("POST https://x/info failed: timed out")
    broker, _ = _connected(monkeypatch)

    async def scenario() -> None:
        with pytest.raises(AdapterError, match="not sent") as caught:
            await broker.submit(_request("m-1", order_type="market", price=None))
        # a refusal, not a lost answer: the runtime must not wait for this order
        assert not isinstance(caught.value, (UnknownOutcome, _http.TransportError))

    _run(_with(broker, scenario))
    assert http.exchange_calls() == []


def test_an_unreadable_success_reply_to_a_submit_is_an_unknown_outcome(
    keyed: None, http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    broker, _ = _connected(monkeypatch)

    async def scenario() -> None:
        monkeypatch.setattr(_http, "post_json", REAL_POST_JSON)
        monkeypatch.setattr(_http, "request", lambda *_, **__: b"<html>gateway</html>")
        with pytest.raises(UnknownOutcome, match="invalid JSON"):
            await broker.submit(_request("c-1"))
        assert set(broker._tracked) == {"c-1"}  # the order may be on the book

    _run(_with(broker, scenario))


def test_restored_orders_get_their_fills_and_can_be_cancelled(
    keyed: None, http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    broker, live = _connected(monkeypatch)
    cloid = w.cloid_for("OLD-1")
    broker.restore_orders(
        [
            RestoredOrder(
                "OLD-1", "HYPERLIQUID:BTC", Side.BUY, Decimal("0.1"), "limit", Decimal(90),
                venue_order_id="4242",
            )
        ]
    )  # fmt: skip
    with pytest.raises(ValueError, match="not a HYPERLIQUID instrument"):
        broker.restore_orders(
            [RestoredOrder("X-1", "BINANCE_USDM:BTCUSDT", Side.BUY, Decimal(1), "limit", None)]
        )
    fill = {"coin": "BTC", "px": "90", "sz": "0.04", "side": "B", "time": 7, "oid": 4242,
            "crossed": False, "fee": "0", "tid": 31, "cloid": cloid}  # fmt: skip
    by_oid = {**fill, "sz": "0.06", "tid": 32}
    del by_oid["cloid"]
    http.exchange_replies = [_cancel_reply(["success"])]

    async def scenario() -> list[Any]:
        live.queue.put_nowait(
            {"channel": "userFills",
             "data": {"isSnapshot": False, "user": SIGNER, "fills": [fill, by_oid]}}
        )  # fmt: skip
        events = await _drain(broker, 2)
        await broker.cancel("OLD-1")
        return events

    events = _run(_with(broker, scenario))
    assert [(e.client_order_id, e.quantity) for e in events] == [
        ("OLD-1", Decimal("0.04")),
        ("OLD-1", Decimal("0.06")),
    ]
    assert http.exchange_calls()[0]["action"] == {
        "type": "cancelByCloid",
        "cancels": [{"asset": 0, "cloid": cloid}],
    }


def test_a_terminal_order_event_retires_its_ids(
    keyed: None, http: FakeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    http.exchange_replies = [RESTING]
    broker, live = _connected(monkeypatch)
    broker._index._keep = 0  # forget at once, to see that the retirement happens

    async def scenario() -> None:
        await broker.submit(_request("c-1"))
        cloid = w.cloid_for("c-1")
        assert broker._index.resolve(cloid, 4242) == "c-1"
        update = {
            "order": {"coin": "BTC", "side": "B", "limitPx": "47000.0", "sz": "0.001", "oid": 4242,
                      "timestamp": 5, "origSz": "0.001", "cloid": cloid},
            "status": "canceled", "statusTimestamp": 6,
        }  # fmt: skip
        live.queue.put_nowait({"channel": "orderUpdates", "data": [update]})
        await _drain(broker, 1)
        assert broker._index.resolve(cloid, 4242) is None and broker._tracked == {}

    _run(_with(broker, scenario))
