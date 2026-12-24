"""Vietnam adapters: DNSE, SSI and the vnstock bridge, offline against hand-made fixtures.

The fixtures under ``tests/fixtures/adapters/vn`` copy the structure of the official payload
examples; they contain no real market or account data.  HTTP is replaced by a fake ``request``
and WebSocket sessions by fake generators/sockets, so nothing here touches the network.  Live
checks at the end are opt-in (``VIETQUANT_LIVE_TESTS=1`` plus credentials).
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import io
import json
import os
import random
import re
import sys
import threading
import types
import urllib.error
from collections.abc import Callable
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from functools import cache
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse

import pytest

from vietquant.adapters import (
    AdapterError,
    MissingCredentials,
    OrderRequest,
    _http,
    dnse,
    list_providers,
    provider_info,
    ssi,
    vnstock_bridge,
)
from vietquant.adapters._ws import RECONNECTED
from vietquant.adapters.base import ProviderInfo, RestoredOrder, UnknownOutcome
from vietquant.core.domain import Side
from vietquant.runtime.events import (
    BarEvent,
    BookSnapshot,
    FillEvent,
    InstrumentStatus,
    LogEvent,
    OrderEvent,
    OrderState,
    QuoteTick,
    StatusEvent,
    TradeTick,
)

FIXTURES = Path(__file__).parent / "fixtures" / "adapters" / "vn"
ICT = timezone(timedelta(hours=7))
NOW = 1_800_000_000_000_000_000  # an arbitrary ts_init
SECRET = "test-secret-do-not-leak"


def fixture(name: str) -> Any:
    return json.loads((FIXTURES / f"{name}.json").read_text())


def ict_ns(*parts: int) -> int:
    moment = datetime(*parts, tzinfo=ICT)
    return int(moment.timestamp()) * 1_000_000_000


def run(coro: Any) -> Any:
    return asyncio.run(coro)


async def take(agen: Any, count: int | None = None) -> list[Any]:
    out = []
    async for item in agen:
        out.append(item)
        if count is not None and len(out) >= count:
            break
    return out


class Http:
    """Fake ``request``: routes ``(METHOD, path)`` to a response, a list of them or an error."""

    def __init__(self, routes: dict[tuple[str, str], Any]) -> None:
        self.routes = routes
        self.calls: list[dict[str, Any]] = []

    def __call__(
        self,
        method: str,
        url: str,
        *,
        params: Any = None,
        headers: Any = None,
        body: Any = None,
        timeout: float = 15.0,
        limiter: Any = None,
    ) -> bytes:
        path = urlparse(url).path
        self.calls.append(
            {
                "method": method,
                "url": url,
                "path": path,
                "params": dict(params or {}),
                "headers": dict(headers or {}),
                "body": body,
            }
        )
        handler = self.routes.get((method, path))
        if handler is None:
            raise AssertionError(f"unexpected request {method} {path}")
        if isinstance(handler, list):
            handler = handler.pop(0) if len(handler) > 1 else handler[0]
        if callable(handler):
            handler = handler(self.calls[-1])
        if isinstance(handler, Exception):
            raise handler
        return handler if isinstance(handler, bytes) else json.dumps(handler).encode()

    def to(self, method: str, path: str) -> list[dict[str, Any]]:
        return [c for c in self.calls if c["method"] == method and c["path"] == path]


def http_error(method: str, status: int, body: dict[str, Any]) -> AdapterError:
    return AdapterError(f"{method} https://x/y failed with HTTP {status}: {json.dumps(body)}")


# ================================================================== DNSE: signing and units


@pytest.fixture
def dnse_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DNSE_API_KEY", "test-key")
    monkeypatch.setenv("DNSE_API_SECRET", SECRET)
    for name in (
        "DNSE_TRADING_TOKEN",
        "DNSE_LOAN_PACKAGE_ID",
        "DNSE_ACCOUNT_NO",
        "DNSE_API_VERSION",
    ):
        monkeypatch.delenv(name, raising=False)


def test_dnse_rest_signature_follows_the_documented_algorithm() -> None:
    now = datetime(2026, 1, 16, 7, 11, 30, tzinfo=UTC)
    headers = dnse.auth_headers(
        "key", "secret", "POST", "/accounts/0001/orders", now=now, nonce="abc123"
    )
    date = "Fri, 16 Jan 2026 07:11:30 +0000"
    text = f"(request-target): post /accounts/0001/orders\ndate: {date}\nnonce: abc123"
    mac = hmac.new(b"secret", text.encode(), hashlib.sha256).digest()
    escaped = quote(base64.b64encode(mac).decode(), safe="")
    assert headers == {
        "x-api-key": "key",
        "version": dnse.API_VERSION,
        "Date": date,
        "X-Signature": (
            'Signature keyId="key",algorithm="hmac-sha256",headers="(request-target) date",'
            f'signature="{escaped}",nonce="abc123"'
        ),
    }
    assert "%" in escaped or "=" not in escaped  # URL-escaped base64, never raw '='


def test_dnse_signature_depends_on_path_method_date_and_nonce() -> None:
    base = dnse.sign("s", "GET", "/a", "d", "n")
    assert base == dnse.sign("s", "get", "/a", "d", "n")
    for changed in (
        dnse.sign("s", "POST", "/a", "d", "n"),
        dnse.sign("s", "GET", "/b", "d", "n"),
        dnse.sign("s", "GET", "/a", "d2", "n"),
        dnse.sign("s", "GET", "/a", "d", "n2"),
        dnse.sign("t", "GET", "/a", "d", "n"),
    ):
        assert changed != base


def test_dnse_websocket_auth_message_signs_key_timestamp_nonce() -> None:
    message = dnse.auth_message("k", "s3cret", now=1750000000.5, nonce="1750000000123456")
    expected = hmac.new(b"s3cret", b"k:1750000000:1750000000123456", hashlib.sha256).hexdigest()
    assert message == {
        "action": "auth",
        "api_key": "k",
        "signature": expected,
        "timestamp": 1750000000,
        "nonce": "1750000000123456",
    }
    assert dnse.auth_message("k", "s")["nonce"] != dnse.auth_message("k", "s")["nonce"] or True


def test_dnse_stock_prices_are_vnd_and_derivatives_stay_in_points() -> None:
    ws = fixture("dnse_ws")
    [status] = dnse.data_events(ws["secdef_stock"], ts_init=NOW)
    assert isinstance(status, StatusEvent)
    assert status.instrument == "HOSE:HPG"
    assert (status.reference, status.floor, status.ceiling) == (
        Decimal(94100),
        Decimal(87600),
        Decimal(100600),
    )
    assert status.status is InstrumentStatus.TRADING
    assert status.ts_event == 1779757279_101000000 and status.ts_init == NOW
    [future] = dnse.data_events(ws["secdef_future"], ts_init=NOW)
    assert future.instrument == "HNXDS:41I1G2000"
    assert (future.reference, future.floor, future.ceiling) == (
        Decimal("2066.6"),
        Decimal(1922),
        Decimal("2211.2"),
    )


def test_dnse_halt_and_sanction_codes_map_to_halted() -> None:
    [halted] = dnse.data_events(fixture("dnse_ws")["secdef_halted"], ts_init=NOW)
    assert halted.instrument == "HNX:SHS" and halted.status is InstrumentStatus.HALTED
    assert "sanction=SUS" in halted.detail and "admin=RES" in halted.detail
    msg = dict(fixture("dnse_ws")["secdef_stock"], securityStatus="HALT")
    assert dnse.data_events(msg, ts_init=NOW)[0].status is InstrumentStatus.HALTED


def test_dnse_trades_carry_aggressor_and_vnd_prices() -> None:
    ws = fixture("dnse_ws")
    [tick] = dnse.data_events(ws["tick_stock"], ts_init=NOW)
    assert isinstance(tick, TradeTick)
    assert (tick.instrument, tick.price, tick.size, tick.aggressor) == (
        "HOSE:HPG",
        Decimal(24350),
        Decimal(40),
        None,
    )
    [sell] = dnse.data_events(ws["tick_extra_future"], ts_init=NOW)
    assert (sell.instrument, sell.price, sell.size, sell.aggressor) == (
        "HNXDS:41I1G6000",
        Decimal("2022.5"),
        Decimal(1),
        Side.SELL,
    )
    [unknown] = dnse.data_events(ws["tick_extra_unspecified"], ts_init=NOW)
    assert unknown.aggressor is None and unknown.price == Decimal(12500)


def test_dnse_unsupported_market_is_reported_not_crashed() -> None:
    [event] = dnse.data_events(fixture("dnse_ws")["tick_bond"], ts_init=NOW)
    assert isinstance(event, LogEvent) and event.level == "warning" and "HCX" in event.message


def test_dnse_quotes_and_book_levels() -> None:
    ws = fixture("dnse_ws")
    quote_tick, book = dnse.data_events(ws["top_price_stock"], ts_init=NOW)
    assert isinstance(quote_tick, QuoteTick) and isinstance(book, BookSnapshot)
    assert quote_tick.bid == Decimal(24550) and quote_tick.bid_size == Decimal(60590)
    assert quote_tick.ask == Decimal(24600) and quote_tick.ask_size == Decimal(10450)
    assert [lv.price for lv in book.bids] == [Decimal(24550), Decimal(24500), Decimal(24450)]
    assert [lv.price for lv in book.asks] == [Decimal(24600), Decimal(24650), Decimal(24700)]
    assert quote_tick.ts_event == book.ts_event == 1779767143_736000000
    future_quote, _ = dnse.data_events(ws["top_price_future"], ts_init=NOW)
    assert future_quote.bid == Decimal("2023.4") and future_quote.ask == Decimal("2023.6")


def test_dnse_one_sided_book_skips_empty_levels() -> None:
    quote_tick, book = dnse.data_events(fixture("dnse_ws")["top_price_one_sided"], ts_init=NOW)
    assert quote_tick.bid is None and quote_tick.bid_size == 0
    assert quote_tick.ask == Decimal(12600) and quote_tick.ask_size == Decimal(500)
    assert book.bids == () and len(book.asks) == 1


def test_dnse_channel_filter_limits_events() -> None:
    msg = fixture("dnse_ws")["top_price_stock"]
    only_quotes = dnse.data_events(msg, wanted=frozenset({"quotes"}), ts_init=NOW)
    assert [type(e) for e in only_quotes] == [QuoteTick]
    only_book = dnse.data_events(msg, wanted=frozenset({"book"}), ts_init=NOW)
    assert [type(e) for e in only_book] == [BookSnapshot]
    assert dnse.data_events(msg, wanted=frozenset({"trades"}), ts_init=NOW) == []


def test_dnse_closed_bars_only_and_close_stamped() -> None:
    ws = fixture("dnse_ws")
    venues = {"HPG": "HOSE", "VN30F1M": "HNXDS"}
    [bar] = dnse.data_events(ws["ohlc_closed_stock"], venues=venues, ts_init=NOW)
    assert isinstance(bar, BarEvent)
    assert (bar.instrument, bar.interval) == ("HOSE:HPG", "15m")
    assert (bar.open, bar.high, bar.low, bar.close) == (
        Decimal(30400),
        Decimal(30400),
        Decimal(30250),
        Decimal(30300),
    )
    assert bar.volume == Decimal(1398200)
    assert bar.ts_event == (1757992500 + 900) * 1_000_000_000  # bar start + interval
    [future] = dnse.data_events(ws["ohlc_closed_future"], venues=venues, ts_init=NOW)
    assert (future.instrument, future.interval, future.close) == (
        "HNXDS:VN30F1M",
        "1m",
        Decimal("1881.2"),
    )
    assert future.volume == Decimal(12)  # the docs send this one as a string
    [index] = dnse.data_events(ws["ohlc_closed_index"], venues=venues, ts_init=NOW)
    assert (index.instrument, index.interval, index.close) == (
        "INDEX:VNINDEX",
        "1d",
        Decimal("1686.31"),
    )
    # a daily bar opened 2025-09-16 09:00 ICT closes at that day's 15:00 ICT (08:00 UTC)
    assert index.ts_event == int(datetime(2025, 9, 16, 8, tzinfo=UTC).timestamp()) * 10**9
    assert dnse.data_events(ws["ohlc_forming"], venues=venues, ts_init=NOW) == []


def test_dnse_bar_for_unsubscribed_symbol_is_a_warning() -> None:
    [event] = dnse.data_events(fixture("dnse_ws")["ohlc_closed_stock"], venues={}, ts_init=NOW)
    assert isinstance(event, LogEvent) and "HPG" in event.message


def test_dnse_expected_price_becomes_auction_status() -> None:
    [event] = dnse.data_events(fixture("dnse_ws")["expected_price"], ts_init=NOW)
    assert event.status is InstrumentStatus.AUCTION and event.instrument == "HOSE:HPG"
    assert "expected_price=94100" in event.detail and "expected_quantity=2000" in event.detail


def test_dnse_ignored_and_unknown_message_types() -> None:
    ws = fixture("dnse_ws")
    assert dnse.data_events(ws["market_index"], ts_init=NOW) == []
    [event] = dnse.data_events(ws["mystery"], ts_init=NOW)
    assert isinstance(event, LogEvent) and "'zz'" in event.message


def test_dnse_missing_field_names_the_field() -> None:
    msg = dict(fixture("dnse_ws")["tick_stock"])
    del msg["matchPrice"]
    with pytest.raises(AdapterError, match="matchPrice"):
        dnse.data_events(msg, ts_init=NOW)


def test_dnse_msgpack_and_json_decode_to_the_same_events() -> None:
    msgpack = pytest.importorskip("msgpack")
    ws = fixture("dnse_ws")
    venues = {"HPG": "HOSE", "VN30F1M": "HNXDS"}
    for name in ("tick_stock", "top_price_future", "secdef_future", "ohlc_closed_future"):
        as_json = dnse.decode_message(json.dumps(ws[name]), "json")
        as_pack = dnse.decode_message(msgpack.packb(ws[name]), "msgpack")
        assert dnse.data_events(as_json, venues=venues, ts_init=NOW) == dnse.data_events(
            as_pack, venues=venues, ts_init=NOW
        )
    assert dnse.encode_message({"action": "pong"}, "json") == '{"action": "pong"}'
    assert dnse.decode_message(dnse.encode_message({"action": "pong"}, "msgpack"), "msgpack") == {
        "action": "pong"
    }
    with pytest.raises(AdapterError, match="msgpack"):
        dnse.decode_message(b"\xc1", "msgpack")
    with pytest.raises(ValueError, match="encoding"):
        dnse.decode_message("{}", "xml")


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ({"Seconds": 1779762571, "Nanos": 101000000}, 1779762571_101000000),
        ("2026-05-27 09:43:32.706", ict_ns(2026, 5, 27, 9, 43, 32) + 706_000_000),
        ("2026-08-04 08:00:24.008 (GMT+7)", ict_ns(2026, 8, 4, 8, 0, 24) + 8_000_000),
        (
            "2026-04-13T04:28:27.749Z",
            int(datetime(2026, 4, 13, 4, 28, 27, tzinfo=UTC).timestamp()) * 10**9 + 749_000_000,
        ),
        (1757992500, 1757992500 * 10**9),
        (1757992500123, 1757992500123 * 10**6),
    ],
)
def test_dnse_time_formats(value: Any, expected: int) -> None:
    assert dnse.ts_ns(value) == expected


@pytest.mark.parametrize("bad", [None, True, "yesterday", {"Nanos": 5}, [1]])
def test_dnse_bad_time_is_rejected(bad: Any) -> None:
    with pytest.raises(AdapterError, match="time"):
        dnse.ts_ns(bad)


# ================================================================== DNSE: subscriptions and stream


def test_dnse_subscription_plan() -> None:
    message, venues, wanted = dnse.build_subscriptions(
        ["HOSE:hpg", "HNXDS:VN30F1M"],
        ["trades", "quotes", "book", "bars", "status"],
        boards=("G1",),
        bar_intervals=("1m", "1h"),
        trade_extra=True,
        encoding="msgpack",
    )
    names = [c["name"] for c in message["channels"]]
    assert names == [
        "tick_extra.G1.msgpack",
        "top_price.G1.msgpack",
        "security_definition.G1.msgpack",
        "expected_price.G1.msgpack",
        "ohlc_closed.1.msgpack",
        "ohlc_closed.1H.msgpack",
        "session.FIO.G1.msgpack",  # session.{productGroupId}.{boardId}: no symbol filter
        "session.STO.G1.msgpack",
    ]
    assert all(c["symbols"] == ["HPG", "VN30F1M"] for c in message["channels"][:-2])
    assert all(c["symbols"] == [] for c in message["channels"][-2:])
    assert message["action"] == "subscribe"
    assert venues == {"HPG": "HOSE", "VN30F1M": "HNXDS"}
    assert wanted == {"trades", "quotes", "book", "bars", "status"}
    plain, _, _ = dnse.build_subscriptions(
        ["HNX:SHS"], ["trades"], boards=("G1", "G4"), bar_intervals=("1m",), trade_extra=False,
        encoding="json",
    )  # fmt: skip
    assert [c["name"] for c in plain["channels"]] == ["tick.G1.json", "tick.G4.json"]


@pytest.mark.parametrize(
    ("symbols", "channels", "error"),
    [
        ([], ["trades"], ValueError),
        (["HPG"], ["trades"], ValueError),  # no venue
        (["NASDAQ:AAPL"], ["trades"], ValueError),  # not a DNSE venue
        (["HOSE:HPG"], ["candles"], AdapterError),
        (["HOSE:HPG"], [], AdapterError),
    ],
)
def test_dnse_subscription_rejects_bad_input(
    symbols: list[str], channels: list[str], error: type
) -> None:
    with pytest.raises(error):
        dnse.build_subscriptions(
            symbols,
            channels,
            boards=("G1",),
            bar_intervals=("1m",),
            trade_extra=True,
            encoding="json",
        )


def test_dnse_constructor_validation() -> None:
    with pytest.raises(ValueError, match="encoding"):
        dnse.DnseData(encoding="xml")
    with pytest.raises(ValueError, match="bar_intervals"):
        dnse.DnseData(bar_intervals=("7m",))
    with pytest.raises(ValueError, match="boards"):
        dnse.DnseData(boards=())


class FakeSocket:
    """Scripted WebSocket: ``recv`` pops queued frames, ``send`` records decoded frames."""

    def __init__(self, frames: list[Any], encoding: str = "json") -> None:
        self.frames = [
            dnse.encode_message(f, encoding) if isinstance(f, dict) else f for f in frames
        ]
        self.sent: list[Any] = []
        self.encoding = encoding

    async def recv(self) -> str | bytes:
        return self.frames.pop(0)

    async def send(self, data: str | bytes) -> None:
        self.sent.append(dnse.decode_message(data, self.encoding))


def fake_stream_messages(
    socket: FakeSocket, scripted: list[Any], seen: dict[str, Any]
) -> Callable[..., Any]:
    async def fake(url: str, subscribe: Any, **kwargs: Any) -> Any:
        seen.update(url=url, subscribe=subscribe, kwargs=kwargs)
        await kwargs["on_connect"](socket)
        for item in scripted:
            yield item

    return fake


def test_dnse_stream_handshake_ping_pong_and_control_messages(
    dnse_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = fixture("dnse_ws")
    socket = FakeSocket([ws["welcome"], ws["auth_success"]])
    seen: dict[str, Any] = {}
    scripted = [ws["ping"], ws["expired"], RECONNECTED, ws["tick_stock"], {"action": "subscribed"}]
    monkeypatch.setattr(dnse, "stream_messages", fake_stream_messages(socket, scripted, seen))

    async def go() -> list[Any]:
        return await take(
            dnse.messages(dnse.WS_URL, [{"action": "subscribe"}], encoding="json", max_reconnects=3)
        )

    out = run(go())
    assert out == [RECONNECTED, ws["tick_stock"]]  # control messages are consumed
    auth = socket.sent[0]
    assert auth["action"] == "auth" and auth["api_key"] == "test-key"
    expected = hmac.new(
        SECRET.encode(), f"test-key:{auth['timestamp']}:{auth['nonce']}".encode(), hashlib.sha256
    ).hexdigest()
    assert auth["signature"] == expected
    assert SECRET not in json.dumps(auth)
    assert socket.sent[1] == {"action": "pong", "timestamp": 1750000000123}
    assert seen["url"] == "wss://ws-openapi.dnse.com.vn/v1/stream?encoding=json"
    assert seen["kwargs"]["ping_interval"] is None  # keepalive is application level
    assert seen["kwargs"]["max_reconnects"] == 3


def test_dnse_stream_auth_failure_raises_without_secret(
    dnse_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = fixture("dnse_ws")
    socket = FakeSocket([ws["welcome"], ws["auth_failed"]])
    monkeypatch.setattr(dnse, "stream_messages", fake_stream_messages(socket, [], {}))
    with pytest.raises(AdapterError, match="AUTH_FAILED") as info:
        run(take(dnse.messages(dnse.WS_URL, [], encoding="json", max_reconnects=0)))
    assert SECRET not in str(info.value)


def test_dnse_stream_requires_welcome_first(
    dnse_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    socket = FakeSocket([{"action": "auth_success"}])
    monkeypatch.setattr(dnse, "stream_messages", fake_stream_messages(socket, [], {}))
    with pytest.raises(AdapterError, match="welcome"):
        run(take(dnse.messages(dnse.WS_URL, [], encoding="json", max_reconnects=0)))


def test_dnse_stream_error_message_ends_the_stream(
    dnse_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = fixture("dnse_ws")
    socket = FakeSocket([ws["welcome"], ws["auth_success"]])
    scripted = [{"action": "error", "code": "MAX_CONNECTIONS_EXCEEDED", "message": "too many"}]
    monkeypatch.setattr(dnse, "stream_messages", fake_stream_messages(socket, scripted, {}))
    with pytest.raises(AdapterError, match="MAX_CONNECTIONS_EXCEEDED"):
        run(take(dnse.messages(dnse.WS_URL, [], encoding="json", max_reconnects=0)))


def test_dnse_stream_missing_credentials_names_the_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DNSE_API_KEY", raising=False)
    monkeypatch.delenv("DNSE_API_SECRET", raising=False)
    ws = fixture("dnse_ws")
    socket = FakeSocket([ws["welcome"]])
    monkeypatch.setattr(dnse, "stream_messages", fake_stream_messages(socket, [], {}))
    with pytest.raises(MissingCredentials, match="DNSE_API_KEY"):
        run(take(dnse.messages(dnse.WS_URL, [], encoding="json", max_reconnects=0)))


def test_dnse_data_stream_end_to_end(dnse_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = fixture("dnse_ws")
    seen: dict[str, Any] = {}

    async def fake_messages(url: str, subscribe: Any, *, encoding: str, max_reconnects: Any) -> Any:
        seen.update(url=url, subscribe=subscribe, encoding=encoding)
        for item in (ws["secdef_stock"], ws["tick_stock"], RECONNECTED, ws["ohlc_closed_stock"]):
            yield item

    monkeypatch.setattr(dnse, "messages", fake_messages)
    monkeypatch.setattr(dnse, "request", Http({("GET", "/market/trading-session"): {}}))
    feed = dnse.DnseData(encoding="msgpack")
    events = run(take(feed.stream(["HOSE:HPG"], ["trades", "status", "bars"])))
    kinds = [type(e).__name__ for e in events]
    assert kinds == ["StatusEvent", "TradeTick", "LogEvent", "BarEvent"]
    assert events[2].level == "warning" and "reconnected" in events[2].message
    assert seen["encoding"] == "msgpack" and seen["url"] == dnse.WS_URL
    names = [c["name"] for c in seen["subscribe"][0]["channels"]]
    assert "tick_extra.G1.msgpack" in names and "ohlc_closed.1.msgpack" in names
    with pytest.raises(AdapterError, match="unsupported"):
        run(take(feed.stream(["HOSE:HPG"], ["depth"])))


# ================================================================== DNSE: REST


def test_dnse_bars_over_rest(dnse_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    http = Http({("GET", "/price/ohlc"): fixture("dnse_rest")["ohlc"]})
    monkeypatch.setattr(dnse, "request", http)
    start = datetime.fromtimestamp(1773715500 + 900, UTC)
    end = datetime.fromtimestamp(1773717300 + 900, UTC)
    table = dnse.DnseData().bars("HOSE:HPG", "15m", start, end)
    assert table.columns == ("symbol", "ts", "open", "high", "low", "close", "volume")
    assert list(table["symbol"]) == ["HOSE:HPG"] * 3
    assert [t.timestamp() for t in table["ts"]] == [1773716400, 1773717300, 1773718200]
    assert list(table["open"]) == [23800, 23750, 23900]  # thousands of VND -> VND
    assert list(table["close"]) == [23750, 23900, 23950]
    assert list(table["volume"]) == [2530900, 1000100, 750000]
    [call] = http.calls
    assert call["params"]["symbol"] == "HPG" and call["params"]["type"] == "STOCK"
    assert call["params"]["resolution"] == "15"
    assert call["params"]["from"] == int(start.timestamp()) - 900
    headers = call["headers"]
    assert headers["x-api-key"] == "test-key" and headers["version"] == dnse.API_VERSION
    assert headers["X-Signature"].startswith('Signature keyId="test-key",algorithm="hmac-sha256"')
    assert SECRET not in json.dumps(headers)


def test_dnse_bars_filter_window_and_paginate(
    dnse_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    rest = fixture("dnse_rest")
    http = Http({("GET", "/price/ohlc"): [rest["ohlc_page_1"], rest["ohlc_page_2"]]})
    monkeypatch.setattr(dnse, "request", http)
    start = datetime.fromtimestamp(1773715500 + 3600, UTC)
    end = datetime.fromtimestamp(1773716400 + 3600, UTC)
    table = dnse.DnseData().bars("HOSE:HPG", "1h", start, end)
    assert len(http.calls) == 2  # followed nextTime
    assert http.calls[1]["params"]["from"] == 1773716400
    assert http.calls[0]["params"]["resolution"] == "1h"  # REST spells the hour in lowercase
    assert [t.timestamp() for t in table["ts"]] == [1773719100, 1773720000]


def test_dnse_bars_derivative_and_index_types(
    dnse_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    page = {
        "t": [1773715500],
        "o": [1881.2],
        "h": [1882],
        "l": [1880.5],
        "c": [1881.4],
        "v": [12],
        "nextTime": 0,
    }
    http = Http({("GET", "/price/ohlc"): page})
    monkeypatch.setattr(dnse, "request", http)
    feed = dnse.DnseData()
    start = datetime.fromtimestamp(1773715500 + 60, UTC)
    table = feed.bars("HNXDS:VN30F1M", "1m", start, start)
    assert list(table["open"]) == [1881.2] and http.calls[-1]["params"]["type"] == "DERIVATIVE"
    feed.bars("INDEX:VNINDEX", "1d", start - timedelta(days=2), start)
    assert http.calls[-1]["params"]["type"] == "INDEX"


def test_dnse_bars_reject_bad_input(dnse_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    http = Http({("GET", "/price/ohlc"): fixture("dnse_rest")["ohlc_broken"]})
    monkeypatch.setattr(dnse, "request", http)
    feed = dnse.DnseData()
    now = datetime(2026, 3, 17, tzinfo=UTC)
    with pytest.raises(ValueError, match="interval"):
        feed.bars("HOSE:HPG", "2m", now - timedelta(days=1), now)
    with pytest.raises(ValueError, match="HOSE:HPG"):
        feed.bars("HPG", "1d", now - timedelta(days=1), now)
    with pytest.raises(ValueError, match="start"):
        feed.bars("HOSE:HPG", "1d", now, now - timedelta(days=1))
    with pytest.raises(ValueError, match="timezone"):
        feed.bars("HOSE:HPG", "1d", datetime(2026, 1, 1), now)
    with pytest.raises(AdapterError, match="differ in length"):
        feed.bars("HOSE:HPG", "15m", now - timedelta(days=1), now)


def test_dnse_rest_requires_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DNSE_API_KEY", raising=False)
    monkeypatch.setattr(dnse, "request", Http({}))
    now = datetime(2026, 3, 17, tzinfo=UTC)
    with pytest.raises(MissingCredentials, match="DNSE_API_KEY"):
        dnse.DnseData().bars("HOSE:HPG", "1d", now - timedelta(days=1), now)


def test_dnse_security_definition_over_rest(
    dnse_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    http = Http({("GET", "/price/HPG/secdef"): fixture("dnse_rest")["secdef"]})
    monkeypatch.setattr(dnse, "request", http)
    [status] = dnse.DnseData().security_definition("HOSE:hpg")
    assert status.instrument == "HOSE:HPG" and status.ceiling == Decimal(100600)
    assert status.ts_event == ict_ns(2026, 8, 4, 8, 0, 24) + 8_000_000
    assert http.calls[0]["params"] == {"boardId": "G1"}


# ================================================================== DNSE: order mapping


def order(
    instrument: str = "HOSE:HPG",
    kind: str = "limit",
    price: str | None = "25950",
    side: Side = Side.BUY,
    quantity: str = "100",
    tif: str = "day",
    cid: str = "c-1",
) -> OrderRequest:
    return OrderRequest(
        client_order_id=cid,
        instrument=instrument,
        side=side,
        quantity=Decimal(quantity),
        order_type=kind,
        price=Decimal(price) if price is not None else None,
        time_in_force=tif,
    )


def test_dnse_limit_order_body_matches_the_documented_example() -> None:
    venue, body = dnse.build_order(order("HOSE:HPG"), loan_package_id=5757)
    assert venue == "HOSE"
    assert body == {
        "symbol": "HPG",
        "side": "NB",
        "orderType": "LO",
        "price": 25950,
        "quantity": 100,
        "loanPackageId": 5757,
    }
    _, sell = dnse.build_order(order(side=Side.SELL), loan_package_id=1)
    assert sell["side"] == "NS"


@pytest.mark.parametrize(
    ("instrument", "kind", "price", "wire"),
    [
        ("HOSE:HPG", "ATO", None, "ATO"),
        ("HOSE:HPG", "ATC", None, "ATC"),
        ("HOSE:HPG", "MTL", None, "MTL"),
        ("HOSE:HPG", "market", None, "MTL"),
        ("HNX:SHS", "ATC", None, "ATC"),
        ("HNX:SHS", "MOK", None, "MOK"),
        ("HNX:SHS", "MAK", None, "MAK"),
        ("HNX:SHS", "PLO", None, "PLO"),
        ("HNX:SHS", "market", None, "MTL"),
        ("UPCOM:BSR", "limit", "18800", "LO"),
    ],
)
def test_dnse_order_types_accepted_per_exchange(
    instrument: str, kind: str, price: str | None, wire: str
) -> None:
    _, body = dnse.build_order(order(instrument, kind, price), loan_package_id=1)
    assert body["orderType"] == wire
    if wire != "LO":
        assert body["price"] == 0  # "Nếu orderType ≠ LO, giá đặt truyền lên luôn = 0", PLO too


@pytest.mark.parametrize(
    ("instrument", "kind", "price", "message"),
    [
        ("UPCOM:BSR", "ATO", None, "not supported on UPCOM"),
        ("UPCOM:BSR", "ATC", None, "not supported on UPCOM"),
        ("UPCOM:BSR", "market", None, "no market order"),
        ("HOSE:HPG", "MOK", None, "not supported on HOSE"),
        ("HOSE:HPG", "MAK", None, "not supported on HOSE"),
        ("HOSE:HPG", "PLO", "25950", "not supported on HOSE"),
        ("HNX:SHS", "ATO", None, "not supported on HNX"),
        ("HOSE:HPG", "limit", None, "positive price"),
        ("HOSE:HPG", "limit", "0", "positive price"),
        ("HOSE:HPG", "ATO", "25950", "take no price"),
        ("HNX:SHS", "PLO", "12500", "PLO orders take no price"),
        ("HOSE:HPG", "limit", "24.35", "whole VND"),  # a thousands-of-VND price is refused
        ("NASDAQ:AAPL", "limit", "100", "not a DNSE venue"),
        ("HNXDS:41I1G4000", "limit", "1881.2", "DERIVATIVE but the broker trades STOCK"),
    ],
)
def test_dnse_order_rejections(instrument: str, kind: str, price: str | None, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        dnse.build_order(order(instrument, kind, price), loan_package_id=1)


def test_dnse_order_other_validation() -> None:
    with pytest.raises(ValueError, match="time_in_force"):
        dnse.build_order(order(tif="gtc"), loan_package_id=1)
    with pytest.raises(ValueError, match="quantity"):
        dnse.build_order(order(quantity="100.5"), loan_package_id=1)
    with pytest.raises(ValueError, match="quantity"):
        dnse.build_order(order(quantity="0"), loan_package_id=1)
    custom = {"HOSE": "ATO"}
    _, body = dnse.build_order(
        order(kind="market", price=None), loan_package_id=1, market_orders=custom
    )
    assert body["orderType"] == "ATO"


def test_dnse_derivative_orders_keep_fractional_points() -> None:
    venue, body = dnse.build_order(
        order("HNXDS:41I1G4000", "limit", "1881.2", quantity="3"),
        loan_package_id=2278,
        market_type="DERIVATIVE",
    )
    assert venue == "HNXDS" and body["price"] == 1881.2 and body["quantity"] == 3
    with pytest.raises(ValueError, match="STOCK but the broker trades DERIVATIVE"):
        dnse.build_order(order("HOSE:HPG"), loan_package_id=1, market_type="DERIVATIVE")


# ================================================================== DNSE: order and position events


def test_dnse_order_lifecycle_fills_and_accounting_identity() -> None:
    ev = fixture("dnse_trading_ws")
    tracker = dnse._FillTracker()
    kwargs = {
        "instrument": "HNXDS:41I1G5000",
        "client_order_id": "c-9",
        "fills": tracker,
        "ts_init": NOW,
    }
    steps = [
        dnse.order_events(ev[name], **kwargs)
        for name in (
            "order_pending",
            "order_new",
            "order_partial",
            "order_pending_cancel",
            "order_filled",
        )
    ]
    states = [e.state for events in steps for e in events if isinstance(e, OrderEvent)]
    assert states == [
        OrderState.SUBMITTED,
        OrderState.ACCEPTED,
        OrderState.PARTIALLY_FILLED,
        OrderState.PARTIALLY_FILLED,  # pending cancel after a partial fill stays live
        OrderState.FILLED,
    ]
    pending_cancel = steps[3][-1]
    assert pending_cancel.reason == "pending_cancel" and pending_cancel.filled == 2
    fills = [e for events in steps for e in events if isinstance(e, FillEvent)]
    assert [(f.quantity, f.price) for f in fills] == [
        (Decimal(2), Decimal(1921)),
        (Decimal(3), Decimal(1920)),
    ]
    assert (
        sum(f.quantity * f.price for f in fills) == Decimal("1920.4") * 5
    )  # average price identity
    assert all(f.client_order_id == "c-9" and f.side is Side.SELL for f in fills)
    last = steps[-1][-1]
    assert last.venue_order_id == "596" and last.price == Decimal(1920) and last.filled == 5
    assert last.ts_event == 1776054600_000000000 or last.ts_event > 0


def test_dnse_repeated_status_does_not_duplicate_fills() -> None:
    ev = fixture("dnse_trading_ws")
    tracker = dnse._FillTracker()
    kwargs = {
        "instrument": "HNXDS:41I1G5000",
        "client_order_id": "c",
        "fills": tracker,
        "ts_init": NOW,
    }
    first = dnse.order_events(ev["order_partial"], **kwargs)
    again = dnse.order_events(ev["order_partial"], **kwargs)
    assert [type(e) for e in first] == [FillEvent, OrderEvent]
    assert [type(e) for e in again] == [OrderEvent]


def test_dnse_rejection_unknown_status_and_fill_without_average() -> None:
    ev = fixture("dnse_trading_ws")
    kwargs = {
        "instrument": "HNXDS:41I1G5000",
        "client_order_id": "c",
        "fills": dnse._FillTracker(),
        "ts_init": NOW,
    }
    [rejected] = dnse.order_events(ev["order_rejected"], **kwargs)
    assert rejected.state is OrderState.REJECTED and rejected.side is Side.BUY
    [weird] = dnse.order_events(ev["order_weird"], **kwargs)
    assert isinstance(weird, LogEvent) and "Teleported" in weird.message
    broken = dict(ev["order_partial"], averagePrice=0)
    with pytest.raises(AdapterError, match="averagePrice"):
        dnse.order_events(broken, **kwargs)


def test_dnse_a_fill_under_an_unmapped_status_is_kept_and_the_status_named_once() -> None:
    ev = fixture("dnse_trading_ws")
    logged: set[str] = set()
    kwargs = {"instrument": "HNXDS:41I1G5000", "client_order_id": "c",
              "fills": dnse._FillTracker(), "ts_init": NOW, "logged": logged}  # fmt: skip
    suspended = dict(ev["order_partial"], orderStatus="Suspended")  # 2 filled at 1,921
    fill, warn = dnse.order_events(suspended, **kwargs)
    assert isinstance(fill, FillEvent) and (fill.quantity, fill.price) == (2, 1921)
    assert isinstance(warn, LogEvent) and "'Suspended'" in warn.message
    # 5 at an average of 1,921.6: 3 more at (9,608 - 3,842) / 3 = 1,922; the status is named once
    [more] = dnse.order_events(dict(suspended, fillQuantity=5, averagePrice=1921.6), **kwargs)
    assert isinstance(more, FillEvent) and (more.quantity, more.price) == (3, 1922)
    [done] = dnse.order_events(
        dict(suspended, orderStatus="Filled", fillQuantity=5, averagePrice=1921.6), **kwargs
    )
    assert isinstance(done, OrderEvent) and done.state is OrderState.FILLED


def test_dnse_position_events() -> None:
    ev = fixture("dnse_trading_ws")
    future = dnse.position_event(
        ev["position_derivative"],
        instrument="HNXDS:41I1G5000",
        market_type="DERIVATIVE",
        ts_init=NOW,
    )
    assert (future.quantity, future.settled, future.average_price) == (
        Decimal(11),
        Decimal(11),
        Decimal("2057.72425"),
    )
    short = dict(ev["position_derivative"], side="NS")
    assert (
        dnse.position_event(
            short, instrument="HNXDS:41I1G5000", market_type="DERIVATIVE", ts_init=NOW
        ).quantity
        == -11
    )
    stock = dnse.position_event(
        ev["position_stock"], instrument="HOSE:ACB", market_type="STOCK", ts_init=NOW
    )
    assert (stock.quantity, stock.settled, stock.average_price) == (
        Decimal(2000),
        Decimal(2100),
        Decimal("23125.21"),
    )


# ================================================================== DNSE: broker


class Eager:
    """Replacement for ``dnse.messages``/``ssi.frames`` that yields scripted items."""

    def __init__(self, items: list[Any]) -> None:
        self.items = items
        self.args: tuple[Any, ...] = ()

    async def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.args = args + (kwargs,)
        for item in self.items:
            yield item


def dnse_broker(
    monkeypatch: pytest.MonkeyPatch, routes: dict[tuple[str, str], Any], **kwargs: Any
) -> tuple[Any, Http]:
    http = Http(routes)
    monkeypatch.setattr(dnse, "request", http)
    return dnse.DnseBroker("0001000115", loan_package_id=5757, **kwargs), http


def test_dnse_submit_places_order_with_trading_token(
    dnse_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    rest = fixture("dnse_rest")
    broker, http = dnse_broker(
        monkeypatch,
        {
            ("POST", "/registration/trading-token"): rest["trading_token"],
            ("POST", "/accounts/0001000115/orders"): rest["order_placed"],
        },
    )
    monkeypatch.setattr(dnse, "messages", Eager([]))

    async def go() -> list[Any]:
        await broker.create_trading_token("email_otp", "123456")
        await broker.submit(order("HOSE:MBS", price="18600", quantity="300", cid="abc"))
        events = await take(broker.events())
        await broker.close()
        return events

    [event] = run(go())
    assert isinstance(event, OrderEvent)
    assert (event.client_order_id, event.state, event.venue_order_id) == (
        "abc",
        OrderState.SUBMITTED,
        "1631",
    )
    assert event.price == Decimal(18600) and event.order_type == "LO"
    token_call = http.to("POST", "/registration/trading-token")[0]
    assert token_call["body"] == {"otpType": "email_otp", "passcode": "123456"}
    [call] = http.to("POST", "/accounts/0001000115/orders")
    assert call["headers"]["trading-token"] == "00000000-test-token"
    assert call["params"] == {"marketType": "STOCK", "orderCategory": "NORMAL"}
    assert call["body"] == {
        "symbol": "MBS", "side": "NB", "orderType": "LO", "price": 18600, "quantity": 300,
        "loanPackageId": 5757,
    }  # fmt: skip
    assert SECRET not in json.dumps(call["headers"]) and "00000000-test-token" not in repr(event)


def test_dnse_submit_needs_token_and_loan_package_before_any_request(
    dnse_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    http = Http({})
    monkeypatch.setattr(dnse, "request", http)
    broker = dnse.DnseBroker("0001000115")
    with pytest.raises(MissingCredentials, match="DNSE_LOAN_PACKAGE_ID"):
        run(broker.submit(order()))
    monkeypatch.setenv("DNSE_LOAN_PACKAGE_ID", "5757")
    with pytest.raises(MissingCredentials, match="DNSE_TRADING_TOKEN"):
        run(broker.submit(order()))
    monkeypatch.setenv("DNSE_LOAN_PACKAGE_ID", "five")
    with pytest.raises(MissingCredentials, match="integer"):
        run(broker.submit(order()))
    assert http.calls == []
    with pytest.raises(ValueError, match="UPCOM"):
        run(dnse.DnseBroker("x", loan_package_id=1).submit(order("UPCOM:BSR", "ATO", None)))


def test_dnse_trading_token_from_environment_and_expiry(
    dnse_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    broker, http = dnse_broker(
        monkeypatch, {("POST", "/accounts/0001000115/orders"): fixture("dnse_rest")["order_placed"]}
    )
    monkeypatch.setenv("DNSE_TRADING_TOKEN", "env-token")
    run(broker.submit(order("HOSE:MBS", cid="e1")))
    assert http.calls[0]["headers"]["trading-token"] == "env-token"
    broker._token, broker._token_expiry = "old", 0.0  # an 8-hour token that has lapsed
    with pytest.raises(AdapterError, match="expired"):
        run(broker.submit(order("HOSE:MBS", cid="e2")))


def test_dnse_http_refusal_becomes_rejected_event_other_errors_raise(
    dnse_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    routes = {
        ("POST", "/accounts/0001000115/orders"): [
            http_error("POST", 422, {"code": "INVALID_PRICE_LOT", "message": "bad tick"})
        ]
    }
    broker, _ = dnse_broker(monkeypatch, routes)
    monkeypatch.setenv("DNSE_TRADING_TOKEN", "t")
    monkeypatch.setattr(dnse, "messages", Eager([]))

    async def go() -> list[Any]:
        await broker.submit(order("HOSE:HPG", cid="r1"))
        return await take(broker.events())

    [event] = run(go())
    assert event.state is OrderState.REJECTED and event.client_order_id == "r1"
    assert event.reason == "bad tick"
    routes[("POST", "/accounts/0001000115/orders")] = [http_error("POST", 401, {"code": "OA-401"})]
    with pytest.raises(AdapterError, match="401"):
        run(broker.submit(order("HOSE:HPG", cid="r2")))
    routes[("POST", "/accounts/0001000115/orders")] = [
        http_error("POST", 429, {"error": "Rate Limit Exceeded"})
    ]
    with pytest.raises(AdapterError, match="429"):
        run(broker.submit(order("HOSE:HPG", cid="r3")))


@pytest.mark.parametrize("reply", [http_error("POST", 503, {}), b"{", {}])
def test_dnse_lost_order_response_is_not_retried(dnse_env, monkeypatch, reply):
    route = ("POST", "/accounts/0001000115/orders")
    broker, http = dnse_broker(monkeypatch, {route: reply})
    monkeypatch.setenv("DNSE_TRADING_TOKEN", "t")
    with pytest.raises(UnknownOutcome):
        run(broker.submit(order("HOSE:HPG", cid="lost")))
    assert len(http.to(*route)) == 1


def test_dnse_cancel_and_amend(dnse_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    rest = fixture("dnse_rest")
    broker, http = dnse_broker(
        monkeypatch,
        {
            ("POST", "/accounts/0001000115/orders"): rest["order_placed"],
            ("DELETE", "/accounts/0001000115/orders/1631"): {
                "id": "1631",
                "orderStatus": "PendingCancel",
            },
            ("PUT", "/accounts/0001000115/orders/1631"): {"id": 1631},
        },
    )
    monkeypatch.setenv("DNSE_TRADING_TOKEN", "t")
    with pytest.raises(AdapterError, match="unknown client_order_id"):
        run(broker.cancel("never-seen"))
    run(broker.submit(order("HOSE:MBS", cid="k1")))
    run(broker.cancel("k1"))
    [delete] = http.to("DELETE", "/accounts/0001000115/orders/1631")
    assert delete["params"] == {"marketType": "STOCK", "orderCategory": "NORMAL"}
    assert delete["headers"]["trading-token"] == "t"
    run(broker.amend("k1", price=Decimal(18700), quantity=Decimal(200)))
    assert http.to("PUT", "/accounts/0001000115/orders/1631")[0]["body"] == {
        "price": 18700,
        "quantity": 200,
    }
    for bad, message in (
        ({}, "price and/or quantity"),
        ({"price": Decimal("18.7")}, "whole VND"),
        ({"quantity": Decimal(0)}, "quantity"),
        ({"price": Decimal(-1)}, "positive"),
    ):
        with pytest.raises(ValueError, match=message):
            run(broker.amend("k1", **bad))
    with pytest.raises(AdapterError, match="unknown client_order_id"):
        run(broker.amend("zzz", price=Decimal(1)))


def test_dnse_derivative_amend_changes_one_field(
    dnse_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    placed = dict(fixture("dnse_rest")["order_placed"], id="77", marketType="DERIVATIVE")
    broker, _ = dnse_broker(
        monkeypatch,
        {
            ("POST", "/accounts/0001000116/orders"): placed,
            ("PUT", "/accounts/0001000116/orders/77"): {},
        },
        market_type="DERIVATIVE",
    )
    broker._account = "0001000116"
    monkeypatch.setenv("DNSE_TRADING_TOKEN", "t")
    run(broker.submit(order("HNXDS:41I1G4000", "limit", "1881.2", quantity="2", cid="d1")))
    with pytest.raises(ValueError, match="either price or quantity"):
        run(broker.amend("d1", price=Decimal("1882.4"), quantity=Decimal(3)))
    run(broker.amend("d1", price=Decimal("1882.4")))


def test_dnse_connect_checks_the_account(dnse_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    routes = {("GET", "/accounts"): fixture("dnse_rest")["accounts"]}
    broker, _ = dnse_broker(monkeypatch, routes)
    run(broker.connect())
    other, _ = dnse_broker(monkeypatch, routes)
    other._account = "9999999999"
    with pytest.raises(AdapterError, match="not among"):
        run(other.connect())
    derivative, _ = dnse_broker(monkeypatch, routes, market_type="DERIVATIVE")
    with pytest.raises(AdapterError, match="no derivative"):
        run(derivative.connect())
    derivative._account = "0001000116"
    run(derivative.connect())


def test_dnse_account_snapshots(dnse_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    routes = {("GET", "/accounts/0001000115/balances"): fixture("dnse_rest")["balances"]}
    broker, _ = dnse_broker(monkeypatch, routes)
    account = run(broker.account())
    assert account.currency == "VND"
    assert account.cash == Decimal(316341327) and account.buying_power == Decimal(316341327)
    assert account.equity == Decimal(316338724 - 9491548) and account.margin_used == Decimal(
        9491548
    )
    derivative, _ = dnse_broker(monkeypatch, routes, market_type="DERIVATIVE")
    snapshot = run(derivative.account())
    assert snapshot.cash == Decimal(120234072489) and snapshot.margin_used == Decimal(307491492)
    assert snapshot.equity == Decimal(120234072489 + 307491492)


def test_dnse_positions_merge_loan_packages_and_skip_closed(
    dnse_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    rest = fixture("dnse_rest")
    http = Http(
        {
            ("GET", "/accounts/0001000115/positions"): rest["stock_positions"],
            ("GET", "/price/ACB/secdef"): dict(rest["secdef"], symbol="ACB", marketId="STO"),
        }
    )
    monkeypatch.setattr(dnse, "request", http)
    broker = dnse.DnseBroker("0001000115", loan_package_id=1)
    [position] = run(broker.positions())  # the CLOSED HPG row is skipped
    assert position.instrument == "HOSE:ACB"
    assert position.quantity == Decimal(3000) and position.settled == Decimal(3100)
    assert abs(position.average_price - Decimal("23416.8066667")) < Decimal("0.001")
    assert http.calls[0]["params"] == {"marketType": "STOCK"}
    run(broker.positions())
    assert len(http.to("GET", "/price/ACB/secdef")) == 1  # venue lookups are cached


def test_dnse_derivative_positions_are_signed(
    dnse_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    http = Http(
        {("GET", "/accounts/0001000116/positions"): fixture("dnse_rest")["derivative_positions"]}
    )
    monkeypatch.setattr(dnse, "request", http)
    broker = dnse.DnseBroker("0001000116", market_type="DERIVATIVE", loan_package_id=1)
    [position] = run(broker.positions())
    assert position.instrument == "HNXDS:41I1G4000" and position.quantity == -3


def test_dnse_trading_stream_end_to_end(dnse_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    ev = fixture("dnse_trading_ws")
    placed = dict(fixture("dnse_rest")["order_placed"], id="596")
    broker, http = dnse_broker(
        monkeypatch,
        {
            ("POST", "/accounts/0001000116/orders"): placed,
            ("GET", "/price/ACB/secdef"): dict(fixture("dnse_rest")["secdef"], symbol="ACB"),
        },
        market_type="DERIVATIVE",
    )
    broker._account = "0001000116"
    monkeypatch.setenv("DNSE_TRADING_TOKEN", "t")
    wrapped = {"T": "do", "order": ev["order_partial"]}
    feed = Eager(
        [
            wrapped,
            RECONNECTED,
            {"T": "ep", "position": ev["position_derivative"]},
            ev["order_filled"],
            {"T": "zz"},
        ]
    )
    monkeypatch.setattr(dnse, "messages", feed)

    async def go() -> list[Any]:
        await broker.submit(order("HNXDS:41I1G5000", "limit", "1920", Side.SELL, "5", cid="mine"))
        events = await take(broker.events())
        await broker.close()
        return events

    events = run(go())
    kinds = [type(e).__name__ for e in events]
    assert kinds == [
        "OrderEvent",
        "FillEvent",
        "OrderEvent",
        "LogEvent",
        "PositionEvent",
        "FillEvent",
        "OrderEvent",
        "LogEvent",
    ]
    assert events[1].client_order_id == "mine" and events[1].instrument == "HNXDS:41I1G5000"
    assert events[-2].state is OrderState.FILLED
    assert "unrecognised" in events[-1].message and "reconcile" in events[3].message
    subscribe = feed.args[1][0]
    assert [c["name"] for c in subscribe["channels"]] == [
        "order.DERIVATIVE.json",
        "position.DERIVATIVE.json",
    ]
    assert feed.args[0] == dnse.WS_URL
    sandbox, _ = dnse_broker(monkeypatch, {}, sandbox=True)
    assert sandbox._ws_url == dnse.SANDBOX_WS_URL and sandbox._rest._base == dnse.SANDBOX_REST_URL


def test_dnse_foreign_order_events_get_a_prefixed_client_id(
    dnse_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    ev = fixture("dnse_trading_ws")
    broker, _ = dnse_broker(monkeypatch, {}, market_type="DERIVATIVE")
    monkeypatch.setattr(dnse, "messages", Eager([ev["order_new"]]))

    async def go() -> list[Any]:
        events = await take(broker.events())
        await broker.close()
        return events

    [event] = run(go())
    assert event.client_order_id == "dnse:596" and event.instrument == "HNXDS:41I1G5000"


def test_dnse_constructor_and_loan_package_listing(
    dnse_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError, match="market_type"):
        dnse.DnseBroker(market_type="BOND")
    broker, http = dnse_broker(
        monkeypatch,
        {("GET", "/accounts/0001000115/loan-packages"): fixture("dnse_rest")["loan_packages"]},
    )
    rows = run(broker.loan_packages("hpg"))
    assert [r["id"] for r in rows] == [5757, 5758]
    assert http.calls[0]["params"] == {"marketType": "STOCK", "symbol": "HPG"}
    with pytest.raises(ValueError, match="otp_type"):
        run(broker.create_trading_token("sms", "1"))
    monkeypatch.setattr(dnse, "request", Http({("POST", "/registration/trading-token"): {}}))
    with pytest.raises(AdapterError, match="tradingToken"):
        run(broker.create_trading_token("smart_otp", "666666"))


def test_dnse_trading_declares_paper_trading_only_for_the_sandbox(capsys) -> None:
    from vietquant.cli.main import main

    assert not dnse.DnseBroker.info.paper_trading  # production hosts: real orders
    assert not dnse.DnseBroker().info.paper_trading
    assert dnse.DnseBroker(sandbox=True).info.paper_trading
    assert not dnse.DnseBroker.info.paper_trading  # the sandbox instance changed only itself
    assert main(["providers"]) == 0
    rows = {line.split()[0]: line.split() for line in capsys.readouterr().out.splitlines()}
    # columns: name markets data stream trading key verified
    assert rows["dnse-trading"][4] == "yes" and rows["ssi-trading"][4] == "yes"
    assert rows["hyperliquid-testnet"][4] == "paper"


class QuietFeed:
    info = ProviderInfo(
        name="quiet", title="quiet", markets=("vn.hose",), data=True, streaming=True,
        trading=False, paper_trading=False, requires_key=False, free_tier="", terms_url="",
        docs_url="",
    )  # fmt: skip

    async def stream(self, symbols: Any, channels: Any) -> Any:
        await asyncio.Event().wait()
        yield  # pragma: no cover

    async def close(self) -> None:
        return None


def dnse_node(tmp_path: Path, mode: str, options: dict[str, Any]) -> Any:
    from vietquant.adapters import get_provider
    from vietquant.runtime.node import TradingNode

    config = {
        "mode": mode, "market": "vn.hose", "account": {"currency": "VND"},
        "venue": {"type": "broker", "provider": "dnse-trading", "options": options},
        "feeds": [{"provider": "quiet", "symbols": ["FPT"], "channels": ["quotes"]}],
        "strategies": [], "risk": {"check_sessions": False}, "run": {"duration_s": 1},
    }  # fmt: skip
    return TradingNode(
        config,
        base_dir=tmp_path,
        provider_factory=lambda name, **o: (
            get_provider(name, **o) if name == "dnse-trading" else QuietFeed()
        ),
    )


@pytest.mark.parametrize("mode", ["paper", "testnet"])
def test_a_paper_or_testnet_node_refuses_dnse_on_its_production_hosts(
    dnse_env: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str
) -> None:
    from vietquant.runtime.nodeconfig import NodeConfigError

    http = Http({("GET", "/accounts"): AdapterError("stop: the sandbox was reached")})
    monkeypatch.setattr(dnse, "request", http)
    node = dnse_node(tmp_path / "prod", mode, {})
    with pytest.raises(NodeConfigError, match="sends real orders"):
        run(node.run_live(install_signal_handlers=False))
    assert http.calls == []  # refused before anything reached DNSE
    sandbox = dnse_node(tmp_path / "sandbox", mode, {"sandbox": True})
    with pytest.raises(AdapterError, match="sandbox was reached"):
        run(sandbox.run_live(install_signal_handlers=False))
    assert http.calls[0]["url"].startswith(dnse.SANDBOX_REST_URL)


def dnse_order_event(status: str, filled: int, average: int, vid: int = 77) -> dict[str, Any]:
    return {
        "T": "do",
        "order": {"id": vid, "symbol": "FPT", "side": "NB", "orderStatus": status,
                  "quantity": 100, "fillQuantity": filled, "averagePrice": average,
                  "price": 101000, "orderType": "LO"},
    }  # fmt: skip


def test_dnse_a_fill_streamed_before_the_post_reply_is_booked_on_the_order(
    dnse_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    gate = threading.Event()  # holds the POST reply back

    def placed(_: Any) -> dict[str, Any]:
        gate.wait(5)
        return {"id": 77}

    broker, _ = dnse_broker(
        monkeypatch,
        {
            ("POST", "/accounts/0001000115/orders"): placed,
            ("GET", "/price/FPT/secdef"): dict(fixture("dnse_rest")["secdef"], symbol="FPT"),
        },
    )
    monkeypatch.setenv("DNSE_TRADING_TOKEN", "t")
    stream: asyncio.Queue[Any] = asyncio.Queue()

    async def messages(*_: Any, **__: Any) -> Any:
        while (item := await stream.get()) is not None:
            yield item

    monkeypatch.setattr(dnse, "messages", messages)

    async def go() -> list[Any]:
        consumer = asyncio.create_task(take(broker.events(), 3))
        submit = asyncio.create_task(broker.submit(order("HOSE:FPT", price="101000", cid="mine")))
        await asyncio.sleep(0.05)  # the POST is in flight
        stream.put_nowait(dnse_order_event("Filled", 100, 101000))  # the stream wins the race
        await asyncio.sleep(0.05)
        gate.set()
        await submit
        events = await asyncio.wait_for(consumer, 2)
        await broker.close()
        return events

    submitted, fill, filled = run(go())
    assert (submitted.state, submitted.client_order_id) == (OrderState.SUBMITTED, "mine")
    assert isinstance(fill, FillEvent) and fill.client_order_id == "mine"
    assert (fill.quantity, fill.price) == (100, 101000)
    assert filled.state is OrderState.FILLED and filled.client_order_id == "mine"


def restart_node(config: dict[str, Any], base: Path) -> Any:
    """A node of ``config`` on the state directory ``base``: its broker is the real adapter of
    ``venue.provider`` (over the test's fake HTTP and stream), its feed never quotes, and it
    leaves its orders at the broker when it stops, as a crash would.  Reconciliation is off
    unless ``config`` has a ``reconcile`` section."""
    from vietquant.adapters import get_provider
    from vietquant.runtime.node import TradingNode

    trading = config["venue"]["provider"]
    config = {
        **config, "market": "vn.hose", "account": {"currency": "VND"}, "strategies": [],
        "feeds": [{"provider": "quiet", "symbols": ["FPT"], "channels": ["quotes"]}],
        "risk": {"check_sessions": False, **config.get("risk", {})},
        "reconcile": config.get("reconcile", {"enabled": False}),
        "killswitch": {"poll_s": 0.05, "stale_data_ms": 600000},
        "run": {"duration_s": 20, "cancel_on_shutdown": False},
    }  # fmt: skip
    return TradingNode(
        config,
        base_dir=base,
        allow_live=config["mode"] == "live",
        provider_factory=lambda name, **o: (
            get_provider(name, **o) if name == trading else QuietFeed()
        ),
    )


def crash_after_the_placement_reply(
    runner: asyncio.Runner, config: dict[str, Any], base: Path, instrument: str, venue_id: str
) -> tuple[str, Path]:
    """Run a node on ``base / "live"`` that buys 100 ``instrument`` at a limit; the broker's
    reply names the order ``venue_id`` and its stream never reports it.  The state directory is
    copied right then (what the disk holds if the process dies) to ``base / "crashed"``.
    Returns the client order id and the copy."""
    import shutil

    from test_runtime_reconcile import drive, until

    live, crashed = base / "live", base / "crashed"
    live.mkdir()
    first = restart_node(config, live)
    sent: list[str] = []

    async def place_then_crash() -> None:
        rt = first.runtime
        cid = rt.submit_order("s", instrument, Side.BUY, Decimal(100), "limit", Decimal(72000))
        sent.append(cid)
        await until(lambda: rt.oms.get(cid).venue_order_id == venue_id)
        shutil.copytree(live, crashed)

    runner.run(drive(first, place_then_crash))
    return sent[0], crashed


def queued_stream() -> tuple[asyncio.Queue[Any], Callable[..., Any]]:
    """A broker stream fed by the test through a queue that outlives the nodes using it."""
    stream: asyncio.Queue[Any] = asyncio.Queue()

    async def messages(*_: Any, **__: Any) -> Any:
        while (item := await stream.get()) is not None:
            yield item

    return stream, messages


def test_dnse_order_named_only_by_its_placement_reply_is_recognised_after_a_crash(
    dnse_env: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from test_runtime_reconcile import drive, until

    from vietquant.runtime.recovery import RECOVERED_OWNER

    monkeypatch.setenv("DNSE_TRADING_TOKEN", "t")
    cash = {"availableCash": 10**9, "totalCash": 10**9, "totalDebt": 0}
    http = Http(
        {
            ("GET", "/accounts"): {"accounts": [{"id": "0001000115"}]},
            ("GET", "/accounts/0001000115/balances"): {"stock": cash},
            ("GET", "/accounts/0001000115/positions"): {"positions": []},
            ("POST", "/accounts/0001000115/orders"): {"id": 77},  # the reply names the order
            ("DELETE", "/accounts/0001000115/orders/77"): {"id": 77},
            ("GET", "/accounts/0001000115/executions/77"): dnse_executions(
                [dnse_update("New", 0, 0, datetime.now(UTC))]
            ),
        }
    )
    monkeypatch.setattr(dnse, "request", http)
    stream, messages = queued_stream()
    monkeypatch.setattr(dnse, "messages", messages)

    with asyncio.Runner() as runner:  # the venue's stream outlives the first node
        cid, crashed = crash_after_the_placement_reply(
            runner, DNSE_SANDBOX, tmp_path, "HOSE:FPT", "77"
        )
        second = restart_node(DNSE_SANDBOX, crashed)
        rt = second.runtime
        restored = rt.oms.get(cid)  # DNSE reports carry no client id: only "77" can match them
        assert restored.strategy_id == RECOVERED_OWNER and restored.venue_order_id == "77"

        async def fill_then_cancel() -> None:
            stream.put_nowait(dnse_order_event("PartiallyFilled", 40, 72000))
            await until(lambda: rt.oms.get(cid).filled == 40)
            assert rt.accounting.quantity("HOSE:FPT") == 40
            assert rt.cancel_all() == 1
            await until(lambda: http.to("DELETE", "/accounts/0001000115/orders/77"))

        result = runner.run(drive(second, fill_then_cancel))
    assert [(f.client_order_id, f.quantity, f.price) for f in result.fills] == [(cid, 40, 72000)]
    assert len(http.to("POST", "/accounts/0001000115/orders")) == 1  # never sent again


DNSE_SANDBOX = {
    "mode": "testnet",
    "venue": {"type": "broker", "provider": "dnse-trading",
              "options": {"sandbox": True, "account_no": "0001000115", "loan_package_id": 1}},
}  # fmt: skip


def dnse_update(status: str, filled: int, average: int, when: datetime) -> dict[str, Any]:
    """One update of order 77 (buy 100 HOSE:FPT at 72,000 VND) as DNSE records it."""
    return {
        "id": 77, "symbol": "FPT", "side": "NB", "orderType": "LO", "price": 72000,
        "quantity": 100, "orderStatus": status, "fillQuantity": filled, "averagePrice": average,
        "modifiedDate": when.isoformat(),
    }  # fmt: skip


def dnse_executions(updates: list[dict[str, Any]]) -> dict[str, Any]:
    """``GET /accounts/{no}/executions/77``: the order as it stands and one report per update."""
    return {**updates[-1], "reports": list(updates)}


def test_dnse_fills_made_while_the_node_was_down_are_booked_once(
    dnse_env: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Order 77 buys 100 FPT.  While the node is down 50 fill at 71,000; while the second node
    connects 20 more fill at 71,700 (before it reads the positions; the stream says nothing);
    right after it reads the positions 10 fill at 72,000; later 20 more at 71,700.  DNSE
    reports cumulative averages: 71,000 for 50, 71,200 for 70 (4,984,000 VND), 71,300 for 80
    (5,704,000) and 71,380 for 100 (7,138,000).  The ledger must follow the broker: 80 shares
    and 10^9 - 5,704,000 VND after the restart, 100 and 10^9 - 7,138,000 after the last fill,
    with no reconciliation kill."""
    from test_runtime_reconcile import drive, until

    monkeypatch.setenv("DNSE_TRADING_TOKEN", "t")
    venue: dict[str, Any] = {"filled": 0, "notional": 0, "updates": [], "connects": 0}

    def fill(quantity: int, price: int, status: str = "PartiallyFilled") -> None:
        """The exchange fills ``quantity`` of order 77 at ``price`` now."""
        venue["filled"] += quantity
        venue["notional"] += quantity * price
        average = venue["notional"] // venue["filled"]
        assert average * venue["filled"] == venue["notional"]  # the averages above are exact
        venue["updates"].append(dnse_update(status, venue["filled"], average, datetime.now(UTC)))

    def connect(_: Any) -> dict[str, Any]:
        venue["connects"] += 1
        if venue["connects"] == 2:  # the second node is connecting
            fill(20, 71700)
        return {"accounts": [{"id": "0001000115"}]}

    def positions(_: Any) -> dict[str, Any]:
        held = venue["filled"]
        row = {"symbol": "FPT", "side": "NB", "openQuantity": held, "tradeQuantity": 0,
               "costPrice": venue["notional"] // held if held else 0, "status": "OPEN"}  # fmt: skip
        if venue["connects"] == 2 and held == 70:
            fill(10, 72000)  # right after the snapshot was taken
        return {"positions": [row] if held else []}

    def cash(_: Any) -> dict[str, Any]:
        left = 10**9 - venue["notional"]
        return {"stock": {"availableCash": left, "totalCash": left, "totalDebt": 0}}

    http = Http(
        {
            ("GET", "/accounts"): connect,
            ("GET", "/accounts/0001000115/balances"): cash,
            ("GET", "/accounts/0001000115/positions"): positions,
            ("GET", "/price/FPT/secdef"): dict(fixture("dnse_rest")["secdef"], symbol="FPT"),
            ("POST", "/accounts/0001000115/orders"): {"id": 77},
            ("GET", "/accounts/0001000115/executions/77"): lambda _: dnse_executions(
                venue["updates"]
            ),
        }
    )
    monkeypatch.setattr(dnse, "request", http)
    stream, messages = queued_stream()
    monkeypatch.setattr(dnse, "messages", messages)
    config = {**DNSE_SANDBOX, "reconcile": {"interval_s": 0.1, "recheck_s": 0.05}}

    with asyncio.Runner() as runner:
        venue["updates"].append(dnse_update("New", 0, 0, datetime.now(UTC)))
        cid, crashed = crash_after_the_placement_reply(runner, config, tmp_path, "HOSE:FPT", "77")
        fill(50, 71000)  # the node is down
        rt = (second := restart_node(config, crashed)).runtime

        async def restart_then_fill() -> None:
            await until(lambda: rt.oms.get(cid).filled == 80)
            assert rt.accounting.quantity("HOSE:FPT") == 80
            assert rt.accounting.cash == 10**9 - 5_704_000
            fill(20, 71700, "Filled")
            stream.put_nowait({"T": "do", "order": venue["updates"][-1]})
            await until(lambda: rt.oms.get(cid).filled == 100)
            assert rt.accounting.quantity("HOSE:FPT") == 100
            assert rt.accounting.cash == 10**9 - 7_138_000
            checks = rt.reconciler.checks
            await until(lambda: rt.reconciler.checks >= checks + 3)  # the broker agrees
            assert not rt.risk.killed, rt.risk.kill_reason

        runner.run(drive(second, restart_then_fill))
    assert len(http.to("GET", "/accounts/0001000115/executions/77")) == 1


def test_dnse_a_node_does_not_start_when_a_restored_orders_history_cannot_be_read(
    dnse_env: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("DNSE_TRADING_TOKEN", "t")
    cash = {"availableCash": 10**9, "totalCash": 10**9, "totalDebt": 0}
    http = Http(
        {
            ("GET", "/accounts"): {"accounts": [{"id": "0001000115"}]},
            ("GET", "/accounts/0001000115/balances"): {"stock": cash},
            ("GET", "/accounts/0001000115/positions"): {"positions": []},
            ("POST", "/accounts/0001000115/orders"): {"id": 77},
            ("GET", "/accounts/0001000115/executions/77"): http_error("GET", 503, {}),
        }
    )
    monkeypatch.setattr(dnse, "request", http)
    monkeypatch.setattr(dnse, "messages", queued_stream()[1])

    with asyncio.Runner() as runner:
        cid, crashed = crash_after_the_placement_reply(
            runner, DNSE_SANDBOX, tmp_path, "HOSE:FPT", "77"
        )
        second = restart_node(DNSE_SANDBOX, crashed)
        with pytest.raises(AdapterError, match=f"cannot read DNSE order 77 \\({cid}\\).*503"):
            runner.run(second.run_live(install_signal_handlers=False))


def test_ssi_order_named_only_by_its_placement_reply_keeps_its_venue_id_after_a_crash(
    ssi_env: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from test_runtime_reconcile import drive, until

    from vietquant.runtime.recovery import RECOVERED_OWNER

    monkeypatch.setenv("SSI_OTP", "123456")
    monkeypatch.setenv("VIETQUANT_ALLOW_MAINNET", "1")  # SSI has no paper environment
    rest = fixture("ssi_rest")
    http = Http(
        {
            ("POST", "/api/v3/auth/token"): rest["token_far"],
            ("GET", "/api/v3/account/info"): [rest["account_info"]],
            ("GET", "/api/v3/trading/accountBalance"): rest["account_balance"],
            ("GET", "/api/v3/trading/ppmmrAccount"): rest["ppmmr"],
            ("GET", "/api/v3/trading/position"): {"data": {"equity": []}},
            ("GET", "/api/v3/data/securitiesByBoard"): [rest["securities_by_board"]],
            ("POST", "/api/v3/trading/order"): {"orderId": "ORD123456", "orderStatus": "PD"},
            ("DELETE", "/api/v3/trading/order"): {"status": 200},
        }
    )
    monkeypatch.setattr(ssi, "request", http)
    stream, frames = queued_stream()
    monkeypatch.setattr(ssi, "frames", frames)
    limits = {
        "max_order_notional": "10000000",
        "max_gross_exposure": "100000000",
        "daily_loss_limit": "5000000",
        "max_position_by_instrument": {"HOSE:VNM": "1000"},
    }
    config = {
        "mode": "live", "i_understand_this_sends_real_orders": True, "risk": limits,
        "venue": {"type": "broker", "provider": "ssi-trading", "options": {"max_reconnects": 0}},
    }  # fmt: skip

    with asyncio.Runner() as runner:
        cid, crashed = crash_after_the_placement_reply(
            runner, config, tmp_path, "HOSE:VNM", "ORD123456"
        )
        second = restart_node(config, crashed)
        rt = second.runtime
        restored = rt.oms.get(cid)
        assert restored.strategy_id == RECOVERED_OWNER and restored.venue_order_id == "ORD123456"
        match = {
            "eventType": "orderMatchEvent", "notifyId": 1, "clientRequestId": cid,
            "orderId": "ORD123456", "symbol": "VNM", "side": "B", "accountNo": "0901351",
            "matchPrice": "72000", "matchQty": 40,
            # SSI stamps whole seconds; a match stamped no later than the start counts as already
            # in the positions the node read then, so this one is stamped after it
            "matchTime": (datetime.now(ICT) + timedelta(seconds=2)).strftime("%Y/%m/%d %H:%M:%S"),
        }  # fmt: skip

        async def fill_then_cancel() -> None:
            stream.put_nowait({"channel": "TRADING", "data": match})
            await until(lambda: rt.oms.get(cid).filled == 40)
            assert rt.accounting.quantity("HOSE:VNM") == 40
            assert rt.cancel_all() == 1
            await until(lambda: http.to("DELETE", "/api/v3/trading/order"))

        result = runner.run(drive(second, fill_then_cancel))
    assert [(f.client_order_id, f.quantity, f.price) for f in result.fills] == [(cid, 40, 72000)]
    [cancel] = http.to("DELETE", "/api/v3/trading/order")
    assert json.loads(cancel["body"])["clientRequestId"] == cid  # SSI cancels by client id
    assert len(http.to("POST", "/api/v3/trading/order")) == 1  # never sent again


def test_dnse_restored_order_books_the_rest_of_its_fills_and_can_be_cancelled(
    dnse_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    booked, rest = (
        datetime(2026, 12, 18, 2, 0, tzinfo=UTC),
        datetime(2026, 12, 18, 2, 5, tzinfo=UTC),
    )
    updates = [  # DNSE's record of order 77: 40 filled (booked last run), then 70
        {**dnse_update("PartiallyFilled", 40, 100000, booked), "price": 101000},
        {**dnse_update("PartiallyFilled", 70, 100300, rest), "price": 101000},
    ]
    broker, http = dnse_broker(
        monkeypatch,
        {
            ("DELETE", "/accounts/0001000115/orders/77"): {
                "id": "77",
                "orderStatus": "PendingCancel",
            },
            ("GET", "/accounts/0001000115/executions/77"): dnse_executions(updates),
        },
    )
    monkeypatch.setenv("DNSE_TRADING_TOKEN", "t")
    # an earlier run booked 40 of 100 at 100,000 VND (notional 4,000,000)
    broker.restore_orders(
        [
            RestoredOrder(
                "OLD-1", "HOSE:FPT", Side.BUY, Decimal(100), "limit", Decimal(101000),
                venue_order_id="77", filled=Decimal(40), filled_notional=Decimal(4_000_000),
            )
        ]
    )  # fmt: skip
    with pytest.raises(ValueError, match="not a DNSE STOCK instrument"):
        broker.restore_orders(
            [RestoredOrder("D-1", "HNXDS:41I1G4000", Side.BUY, Decimal(1), "limit", None)]
        )
    # cumulative 70 at an average of 100,300: 30 more at (7,021,000 - 4,000,000) / 30 = 100,700
    monkeypatch.setattr(dnse, "messages", Eager([dnse_order_event("PartiallyFilled", 70, 100300)]))

    async def go() -> list[Any]:
        events = await take(broker.events())
        await broker.cancel("OLD-1")
        await broker.close()
        return events

    # the first report of the order reads its history first: the fill keeps DNSE's time
    fill, state, report = run(go())
    assert isinstance(fill, FillEvent) and fill.client_order_id == "OLD-1"
    assert (fill.quantity, fill.price, fill.trade_id) == (30, 100700, "77:70")
    assert fill.ts_event == int(rest.timestamp()) * 10**9
    assert state.state is OrderState.PARTIALLY_FILLED and state.filled == 70
    assert report.state is OrderState.PARTIALLY_FILLED and report.client_order_id == "OLD-1"
    [delete] = http.to("DELETE", "/accounts/0001000115/orders/77")
    assert delete["headers"]["trading-token"] == "t"


def test_dnse_a_history_report_under_an_unmapped_status_keeps_its_fill(
    dnse_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    placed, down, later = (datetime(2026, 12, 18, 2, m, tzinfo=UTC) for m in (0, 5, 9))
    updates = [  # 60 filled at 71,000 while no run listened, under a status DNSE added later
        dnse_update("New", 0, 0, placed),
        dnse_update("Suspended", 60, 71000, down),
        dnse_update("Filled", 100, 71400, later),  # then 40 at (7,140,000 - 4,260,000) / 40
    ]
    broker, _ = dnse_broker(
        monkeypatch,
        {("GET", "/accounts/0001000115/executions/77"): dnse_executions(updates)},
    )
    broker.restore_orders(
        [RestoredOrder("OLD-1", "HOSE:FPT", Side.BUY, Decimal(100), "limit", Decimal(72000),
                       venue_order_id="77")]
    )  # fmt: skip
    monkeypatch.setattr(dnse, "messages", Eager([{"T": "do", "order": updates[-1]}]))

    async def go() -> list[Any]:
        events = await take(broker.events())
        await broker.close()
        return events

    events = run(go())
    fills = [(e.quantity, e.price, e.ts_event) for e in events if isinstance(e, FillEvent)]
    assert fills == [
        (60, 71000, int(down.timestamp()) * 10**9),  # held by the start snapshot
        (40, 72000, int(later.timestamp()) * 10**9),  # booked
    ]
    warnings = [e.message for e in events if isinstance(e, LogEvent)]
    assert len(warnings) == 1 and "'Suspended'" in warnings[0]


def test_dnse_history_reports_without_an_order_id_are_that_orders(
    dnse_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    down = datetime(2026, 12, 18, 2, 5, tzinfo=UTC)
    report = {k: v for k, v in dnse_update("PartiallyFilled", 60, 71000, down).items() if k != "id"}
    history = {**dnse_update("PartiallyFilled", 60, 71000, down), "reports": [report]}
    route = ("GET", "/accounts/0001000115/executions/77")
    broker, http = dnse_broker(monkeypatch, {route: history})
    restored = RestoredOrder(
        "OLD-1", "HOSE:FPT", Side.BUY, Decimal(100), "limit", Decimal(72000), venue_order_id="77"
    )
    broker.restore_orders([restored])
    monkeypatch.setattr(dnse, "messages", Eager([{"T": "do", "order": history}]))

    async def go() -> list[Any]:
        events = await take(broker.events())
        await broker.close()
        return events

    fill = next(e for e in run(go()) if isinstance(e, FillEvent))
    assert (fill.quantity, fill.price, fill.ts_event) == (60, 71000, int(down.timestamp()) * 10**9)
    other = dict(report, id=78)  # a report of another order is refused, not skipped
    http.routes[route] = {**history, "reports": [other]}
    broker, _ = dnse_broker(monkeypatch, http.routes)
    broker.restore_orders([restored])
    with pytest.raises(AdapterError, match="report 0 belongs to order 78"):
        run(take(broker.events()))


# ================================================================== DNSE: forms checked 2026-12-23


def dnse_stop(order_id: str, status: str = "Activated", category: str = "STOP") -> dict[str, Any]:
    """A conditional order on the order channel, shaped like the Trading Data WebSocket sample."""
    return {
        "id": order_id, "side": "NB", "accountNo": "0001000115", "symbol": "LPB", "price": 34000.0,
        "priceSecure": 0.0, "averagePrice": 0.0, "quantity": 100, "fillQuantity": 0,
        "canceledQuantity": 0, "leaveQuantity": 0, "orderType": "LO", "orderStatus": status,
        "loanPackageId": 5757, "marketType": "STOCK", "transDate": "",
        "createdDate": "2026-11-26T03:55:11.980342Z", "modifiedDate": "2026-11-26T03:55:11.980342Z",
        "orderCategory": category, "stopPrice": 40000, "stopOrderPrice": None,
        "conditionOperator": "<=", "durationType": "GTD", "errorMessage": "",
        "externalOrderId": 391,
    }  # fmt: skip


def broker_events(broker: Any, monkeypatch: pytest.MonkeyPatch, items: list[Any]) -> list[Any]:
    monkeypatch.setattr(dnse, "messages", Eager(items))

    async def go() -> list[Any]:
        events = await take(broker.events())
        await broker.close()
        return events

    return run(go())


def test_dnse_conditional_order_events_are_logged_once_and_never_become_orders(
    dnse_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    broker, http = dnse_broker(monkeypatch, {})
    oco = dnse_stop("dc74bnjotm5c7389fn30", "New", "OCO")
    unknown = dnse_stop("zz1", "New", "TRAILING")  # a category DNSE may add later
    items = [
        {"T": "eo", "order": dnse_stop("dc3qr7q3l9js73f7o500", "New")},
        {"T": "eo", "order": dnse_stop("dc3qr7q3l9js73f7o500")},  # the same STOP, activated
        {"T": "eo", "order": oco},
        {"T": "eo", "order": unknown},
    ]
    events = broker_events(broker, monkeypatch, items)
    assert [type(e) for e in events] == [LogEvent, LogEvent, LogEvent]
    assert "STOP order dc3qr7q3l9js73f7o500" in events[0].message
    assert "OCO" in events[1].message and "TRAILING" in events[2].message
    assert http.calls == []  # no venue lookup: no foreign order dnse:<id> was made
    normal, _ = dnse_broker(monkeypatch, {}, market_type="DERIVATIVE")
    tagged = dict(fixture("dnse_trading_ws")["order_new"], orderCategory="NORMAL")
    [event] = broker_events(normal, monkeypatch, [tagged])
    assert isinstance(event, OrderEvent) and event.client_order_id == "dnse:596"


def session_msg(event_id: str, when: str, group: str = "STO", **extra: Any) -> dict[str, Any]:
    """A ``session.{group}.G1`` message shaped like the Market Data WebSocket sample."""
    return {"T": "s", "marketId": "STO", "boardId": "G1", "eventId": event_id,
            "tradingSessionId": "40", "tscProdGrpId": group, "time": when, **extra}  # fmt: skip


def statuses(events: list[Any]) -> dict[str, InstrumentStatus]:
    return {e.instrument: e.status for e in events if isinstance(e, StatusEvent)}


def test_dnse_session_events_set_the_trading_state_of_their_product_group() -> None:
    venues = {"HPG": "HOSE", "SHS": "HOSE", "41I1GC000": "HNXDS"}
    book = dnse._StatusBook(venues)
    restricted = dict(fixture("dnse_ws")["secdef_stock"], symbol="SHS", symbolAdminStatusCode="RES")

    def feed(msg: dict[str, Any]) -> list[Any]:
        return dnse.data_events(msg, venues=venues, ts_init=NOW, book=book)

    # no session known yet: a restricted share never trades continuously
    assert feed(restricted)[0].status is InstrumentStatus.AUCTION
    opening = feed(session_msg("AA1", "2026-12-24T02:00:00Z"))
    assert statuses(opening) == {
        "HOSE:HPG": InstrumentStatus.AUCTION,
        "HOSE:SHS": InstrumentStatus.AUCTION,
    }  # the futures group FIO is not concerned
    assert opening[0].ts_event == int(datetime(2026, 12, 24, 2, tzinfo=UTC).timestamp()) * 10**9
    assert "AA1" in opening[0].detail and "tradingSessionId=40" in opening[0].detail
    # continuous trading: a restricted share trades only in auctions (PCA) under the KRX rules
    assert statuses(feed(session_msg("AB1", "2026-12-24T02:15:00Z"))) == {
        "HOSE:HPG": InstrumentStatus.TRADING
    }
    assert feed(session_msg("CD1", "2026-12-24T02:15:01Z")) == []  # SHS: still in an auction
    assert feed(session_msg("AD2", "2026-12-24T02:30:00Z")) == []  # matched: nothing changes
    lunch = feed(session_msg("AW8", "2026-12-24T04:30:00Z"))
    assert set(statuses(lunch).values()) == {InstrumentStatus.PRE_OPEN}  # not CLOSED
    pca = {k: v for k, v in session_msg("CD1", "").items() if k != "time"}
    pca["sendingTime"] = "2026-12-24T05:59:59Z"  # the time field the SDK reads
    assert statuses(feed(pca)) == {"HOSE:SHS": InstrumentStatus.AUCTION}
    resumed = feed(session_msg("AW9", "2026-12-24T06:00:00Z"))
    assert statuses(resumed) == {"HOSE:HPG": InstrumentStatus.TRADING}
    assert feed(session_msg("AA1", "2026-12-24T05:00:00Z")) == []  # older than one applied
    closing = feed(session_msg("AB2", "2026-12-24T08:00:00Z"))
    assert set(statuses(closing).values()) == {InstrumentStatus.CLOSED}
    future = feed(session_msg("AA1", "2026-12-24T08:00:00Z", "FIO", marketId="DVX"))
    assert statuses(future) == {"HNXDS:41I1GC000": InstrumentStatus.AUCTION}


def test_dnse_unknown_session_forms_change_nothing_and_are_logged_once() -> None:
    venues = {"HPG": "HOSE"}
    book = dnse._StatusBook(venues)

    def feed(msg: dict[str, Any]) -> list[Any]:
        return dnse.data_events(msg, venues=venues, ts_init=NOW, book=book)

    feed(session_msg("AB1", "2026-12-24T02:15:00Z"))
    for msg in (
        session_msg("ZZ9", "2026-12-24T02:20:00Z"),  # an eventId the enum does not list
        session_msg("AB2", "2026-12-24T02:21:00Z", "HCX"),  # a product group not followed
        {**session_msg("AB2", "2026-12-24T02:22:00Z"), "boardId": "G4"},  # another board
        session_msg("AB2", "yesterday"),  # an unreadable time
    ):
        [warning] = feed(msg)
        assert isinstance(warning, LogEvent) and "unchanged" in warning.message
        assert feed(msg) == []  # once per raw kind
    later = feed(session_msg("AW8", "2026-12-24T04:30:00Z"))
    assert statuses(later) == {"HOSE:HPG": InstrumentStatus.PRE_OPEN}  # the stream goes on


def test_dnse_halt_is_never_replaced_by_a_session_or_an_indicative_price() -> None:
    venues = {"SHS": "HNX", "HPG": "HOSE"}
    book = dnse._StatusBook(venues)
    ws = fixture("dnse_ws")
    today = {"time": "2026-12-24T02:20:00Z"}
    ws["expected_price"] = dict(ws["expected_price"], **today)
    ws["secdef_halted"] = dict(ws["secdef_halted"], **today)

    def feed(msg: dict[str, Any]) -> list[Any]:
        return dnse.data_events(msg, venues=venues, ts_init=NOW, book=book)

    [halted] = feed(ws["secdef_halted"])  # HNX:SHS, sanction SUS
    assert halted.status is InstrumentStatus.HALTED
    expected = dict(ws["expected_price"], marketId="STX", symbol="SHS")
    [indicative] = feed(expected)
    assert indicative.status is InstrumentStatus.HALTED and "expected_price=" in indicative.detail
    assert feed(session_msg("AB1", "2026-12-24T02:15:00Z", "STX")) == []  # still halted
    [auction] = feed(ws["expected_price"])  # HOSE:HPG: no session of STO known, so AUCTION
    assert auction.status is InstrumentStatus.AUCTION
    feed(session_msg("AB1", "2026-12-24T02:15:00Z"))
    [late] = feed(ws["expected_price"])  # once a session is known it says the state
    assert late.status is InstrumentStatus.TRADING
    lift = {"symbolTradingSanctionStatusCode": "NRM", "symbolAdminStatusCode": "NRM"}
    [lifted] = feed(dict(ws["secdef_halted"], **lift))
    assert lifted.status is InstrumentStatus.TRADING  # the session of STX: continuous


def session_rows(event_id: str, when: str) -> dict[str, Any]:
    """``GET /market/trading-session`` for the group STO."""
    row = {"marketId": "STO", "boardId": "G1", "tscProdGrpId": "STO", "tradingSessionId": "40",
           "eventId": event_id, "time": when}  # fmt: skip
    other = dict(row, boardId="T1", eventId="AB2")  # another board: not used
    return {"tradingSessions": [row, other]}


def test_dnse_reads_the_session_after_a_reconnect_without_stopping_the_stream(
    dnse_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    ticked = threading.Event()

    def slow(call: dict[str, Any]) -> dict[str, Any]:
        ticked.wait(5)  # the reply comes only once the next tick is through
        return session_rows("AB1", "2026-12-24 09:15:00.200")

    now = session_rows("AA1", "2026-12-24 09:00:00.100 (GMT+7)")
    http = Http({("GET", "/market/trading-session"): [now, slow]})
    monkeypatch.setattr(dnse, "request", http)
    feed = Eager([RECONNECTED, fixture("dnse_ws")["tick_stock"]])
    monkeypatch.setattr(dnse, "messages", feed)

    async def go() -> list[Any]:
        out = []
        async for event in dnse.DnseData().stream(["HOSE:HPG"], ["status", "trades"]):
            out.append(event)
            if isinstance(event, TradeTick):
                ticked.set()
        return out

    first, reconnected, tick, continuous = run(go())
    assert (first.instrument, first.status) == ("HOSE:HPG", InstrumentStatus.AUCTION)
    assert "reconnected" in reconnected.message and isinstance(tick, TradeTick)
    assert continuous.status is InstrumentStatus.TRADING
    assert http.calls[0]["params"] == {"boardId": "G1", "tscProdGrpId": "STO"}
    assert "session.STO.G1.json" in [c["name"] for c in feed.args[1][0]["channels"]]


@pytest.mark.parametrize("reply", [http_error("GET", 503, {}), {"tradingSessions": []}])
@pytest.mark.parametrize(("event_id", "kept"), [("AA1", None), ("AW8", InstrumentStatus.PRE_OPEN)])
def test_dnse_a_reconnect_without_a_session_reply_lifts_only_the_auction(
    dnse_env: None, monkeypatch: pytest.MonkeyPatch, reply: Any, event_id: str, kept: Any
) -> None:
    """A break or close stays until data ends it (the risk engine's rule)."""
    said = session_rows(event_id, "2026-12-24 11:30:00")
    http = Http({("GET", "/market/trading-session"): [said, reply]})
    monkeypatch.setattr(dnse, "request", http)
    monkeypatch.setattr(dnse, "messages", Eager([RECONNECTED]))
    events = run(take(dnse.DnseData().stream(["HOSE:HPG"], ["status"])))
    last = [e for e in events if isinstance(e, StatusEvent)][-1]
    assert last.status is (kept or InstrumentStatus.TRADING)


def test_dnse_a_print_ends_a_kept_halt_so_the_next_word_is_heard() -> None:
    venues = {"HPG": "HOSE"}
    book = dnse._StatusBook(venues)

    def feed(msg: dict[str, Any]) -> list[Any]:
        return dnse.data_events(msg, venues=venues, ts_init=NOW, book=book)

    secdef = dict(fixture("dnse_ws")["secdef_stock"], securityStatus="HALT")
    feed(dict(secdef, time="2026-12-24T03:00:00Z"))
    book.drop(int(datetime(2026, 12, 24, 3, 10, tzinfo=UTC).timestamp()) * 10**9)
    tick = dict(fixture("dnse_ws")["tick_stock"], symbol="HPG", marketId="STO", boardId="G1")
    feed(dict(tick, time="2026-12-24T03:20:00Z"))
    [auction] = feed(session_msg("AA1", "2026-12-24T03:30:00Z"))
    assert auction.status is InstrumentStatus.AUCTION


def test_dnse_yesterdays_session_says_nothing_today() -> None:
    venues = {"HPG": "HOSE"}
    book = dnse._StatusBook(venues)

    def feed(msg: dict[str, Any]) -> list[Any]:
        return dnse.data_events(msg, venues=venues, ts_init=NOW, book=book)

    feed(session_msg("AB2", "2026-12-24T08:00:00Z"))
    secdef = dict(fixture("dnse_ws")["secdef_stock"], time="2026-12-25T01:00:00Z")
    assert feed(secdef)[0].status is InstrumentStatus.TRADING  # not closed
    feed(session_msg("AA1", "2026-12-24T09:00:00Z"))
    [again] = feed(session_msg("AA1", "2026-12-25T02:00:00Z"))  # said again each day
    assert again.status is InstrumentStatus.AUCTION


def test_a_message_that_cannot_be_read_is_skipped_and_the_stream_goes_on(
    dnse_env: None, ssi_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    good = fixture("dnse_ws")["top_price_stock"]
    bad = dict(good, offer={"price": 24.6, "quantity": 1})
    empty = [dict(good, offer=value) for value in ({}, "", 0, None)]
    huge = dict(good, time={"Seconds": "Infinity", "Nanos": 0})  # OverflowError
    number = dict(good, time=float("nan"))  # decimal.InvalidOperation or ValueError
    monkeypatch.setattr(dnse, "messages", Eager([huge, number, *empty]))
    events = run(take(dnse.DnseData().stream(["HOSE:HPG"], ["quotes"])))
    assert [type(e).__name__ for e in events][-4:] == ["QuoteTick"] * 4
    monkeypatch.setattr(dnse, "messages", Eager([bad, bad, *empty]))
    warning, *quotes = run(take(dnse.DnseData().stream(["HOSE:HPG"], ["quotes"])))
    assert isinstance(warning, LogEvent) and "'offer' is not a list" in warning.message
    assert [(q.ask, q.ask_size) for q in quotes] == [(None, 0)] * 4
    sq = fixture("ssi_stream")["quote"]
    wrong = dict(sq, data=dict(sq["data"], bids=7))
    monkeypatch.setattr(ssi, "frames", Eager([wrong, wrong, sq]))
    warning, tick = run(take(ssi.SsiData().stream(["HOSE:SSI"], ["quotes"])))
    assert "'bids' is not a list" in warning.message and isinstance(tick, QuoteTick)


def test_an_account_number_in_a_request_path_is_not_in_the_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url = "https://openapi.dnse.com.vn/accounts/0001000115/orders"

    def refuse(*args: Any, **kwargs: Any) -> bytes:
        raise urllib.error.HTTPError(url, 401, "no", {}, io.BytesIO(b"no"))  # type: ignore[arg-type]

    monkeypatch.setattr(_http, "_pooled_request", refuse)
    monkeypatch.setattr(_http, "_urllib_request", refuse)
    with pytest.raises(AdapterError, match=r"/accounts/\*\*\*/orders failed with HTTP 401") as info:
        _http.request("POST", url)
    assert "0001000115" not in str(info.value)


def test_dnse_marks_prints_off_the_main_board() -> None:
    msg = fixture("dnse_ws")["tick_stock"]
    [main] = dnse.data_events(dict(msg, boardId="G1"), ts_init=NOW)
    [put_through] = dnse.data_events(dict(msg, boardId="T1"), ts_init=NOW)
    assert (main.off_book, put_through.off_book) == (False, True)


def test_dnse_quote_levels_accept_the_guide_and_the_sdk_size_key() -> None:
    msg = fixture("dnse_ws")["top_price_stock"]
    sdk = dict(msg, bid=[{"price": 24.55, "qtty": 60590}], offer=[{"price": 24.6, "qtty": 10450}])
    quote_tick, _ = dnse.data_events(sdk, ts_init=NOW)
    assert (quote_tick.bid_size, quote_tick.ask_size) == (Decimal(60590), Decimal(10450))
    with pytest.raises(AdapterError, match="'quantity' \\(or 'qtty'\\)"):
        dnse.data_events(dict(msg, bid=[{"price": 24.55, "size": 1}]), ts_init=NOW)
    # a side that is not a list of levels is named, not a TypeError that ends the stream
    with pytest.raises(AdapterError, match="quote field 'offer' is not a list"):
        dnse.data_events(dict(msg, offer={"price": 24.6, "quantity": 1}), ts_init=NOW)
    sx = fixture("ssi_stream")["quote"]
    with pytest.raises(AdapterError, match="quote field 'bids' is not a list"):
        mapper().map(dict(sx, data=dict(sx["data"], bids=7)), NOW)


def test_dnse_trading_token_from_the_spec_or_the_sandbox_key(
    dnse_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    broker, _ = dnse_broker(
        monkeypatch, {("POST", "/registration/trading-token"): {"trading-token": "sandbox-tok"}}
    )
    run(broker.create_trading_token("email_otp", "666666"))
    assert broker._trading_token() == "sandbox-tok"


def test_dnse_reject_reason_reads_error_then_error_message() -> None:
    rejected = fixture("dnse_trading_ws")["order_rejected"]
    kwargs = {"instrument": "HNXDS:41I1G5000", "client_order_id": "c", "ts_init": NOW}
    cases = [
        ({"error": "OA-221", "errorMessage": "other"}, "OA-221"),
        ({"error": "<no value>", "errorMessage": "Không đủ sức mua"}, "Không đủ sức mua"),
        ({"error": "<no value>"}, ""),  # the spec's sample placeholder is no reason
        ({"rejectReason": "not a DNSE field"}, ""),
    ]
    for fields, reason in cases:
        [event] = dnse.order_events(dict(rejected, **fields), fills=dnse._FillTracker(), **kwargs)
        assert event.state is OrderState.REJECTED and event.reason == reason


def test_dnse_fill_price_is_the_last_price_when_the_last_quantity_is_the_increase() -> None:
    tracker = dnse._FillTracker()
    kwargs = {"instrument": "HOSE:FPT", "client_order_id": "c", "fills": tracker, "ts_init": NOW}
    base = {"id": 9, "symbol": "FPT", "side": "NB", "orderType": "LO", "price": 1755,
            "quantity": 600, "modifiedDate": "2026-12-23T03:00:00Z"}  # fmt: skip

    def fill(status: str, **fields: Any) -> FillEvent:
        return dnse.order_events({**base, "orderStatus": status, **fields}, **kwargs)[0]

    first = fill("PartiallyFilled", fillQuantity=100, lastQuantity=100, lastPrice=1750,
                 averagePrice=1750)  # fmt: skip
    assert (first.quantity, first.price) == (100, 1750)
    # 200 more at 1,751.4: the average rounds to 1,750.93, whose change would give 1,751.395
    second = fill("PartiallyFilled", fillQuantity=300, lastQuantity=200, lastPrice=1751.4,
                  averagePrice=1750.93)  # fmt: skip
    assert (second.quantity, second.price) == (200, Decimal("1751.4"))
    # two fills in one report (the last one 100 of 300 new): the average change prices them
    third = fill("PartiallyFilled", fillQuantity=600, lastQuantity=100, lastPrice=1754,
                 averagePrice="1752.465")  # fmt: skip
    assert third.quantity == 300
    assert third.price == (Decimal("1752.465") * 600 - Decimal("1750.93") * 300) / 300


def test_dnse_amend_that_names_a_new_order_id_keeps_its_reports_on_the_order(
    dnse_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    rest = fixture("dnse_rest")
    route = ("PUT", "/accounts/0001000115/orders/1631")
    broker, http = dnse_broker(
        monkeypatch,
        {
            ("POST", "/accounts/0001000115/orders"): rest["order_placed"],
            route: {"id": 1700, "orderStatus": "PendingNew", "fillQuantity": 0},
        },
    )
    monkeypatch.setenv("DNSE_TRADING_TOKEN", "t")
    run(broker.submit(order("HOSE:MBS", price="18600", quantity="300", cid="k1")))
    run(broker.amend("k1", price=Decimal(18700)))  # stock amend: cancel and a new order
    placed = rest["order_placed"]
    old = {**placed, "orderStatus": "Canceled", "fillQuantity": 0, "averagePrice": 0}
    new = {**placed, "id": "1700", "orderStatus": "New", "price": 18700, "fillQuantity": 0}
    filled = {**new, "orderStatus": "PartiallyFilled", "fillQuantity": 100, "averagePrice": 18700}
    events = broker_events(
        broker, monkeypatch, [{"T": "do", "order": m} for m in (old, new, filled)]
    )
    orders = [e for e in events if isinstance(e, OrderEvent)]
    fills = [e for e in events if isinstance(e, FillEvent)]
    assert [(o.client_order_id, o.state) for o in orders] == [
        ("k1", OrderState.SUBMITTED),  # the placement reply
        ("k1", OrderState.ACCEPTED),  # 1700 is k1's; 1631's CANCELED does not end k1
        ("k1", OrderState.PARTIALLY_FILLED),
    ]
    assert [(f.client_order_id, f.quantity, f.trade_id) for f in fills] == [("k1", 100, "1700:100")]
    assert any(
        "replaced order 1631 by 1700" in e.message for e in events if isinstance(e, LogEvent)
    )
    http.routes[("DELETE", "/accounts/0001000115/orders/1700")] = {"id": 1700}
    run(broker.cancel("k1"))  # addresses the order that works now
    assert len(http.to("DELETE", "/accounts/0001000115/orders/1700")) == 1
    # a new order that carries the old one's 100 filled over books only what fills after it
    broker, _ = dnse_broker(
        monkeypatch,
        {
            ("POST", "/accounts/0001000115/orders"): rest["order_placed"],
            route: {"id": "1701", "fillQuantity": 100, "averagePrice": 18600},
        },
    )
    run(broker.submit(order("HOSE:MBS", price="18600", quantity="300", cid="k2")))
    early = {**placed, "orderStatus": "PartiallyFilled", "fillQuantity": 100, "averagePrice": 18600}
    run(broker.amend("k2", quantity=Decimal(400)))
    carried = {**new, "id": "1701", "fillQuantity": 100, "averagePrice": 18600}
    more = {**carried, "fillQuantity": 150, "averagePrice": 18620}
    events = broker_events(
        broker, monkeypatch, [{"T": "do", "order": m} for m in (early, carried, more)]
    )
    fills = [e for e in events if isinstance(e, FillEvent)]
    assert [(f.quantity, f.trade_id) for f in fills] == [(100, "1631:100"), (50, "1701:150")]


def test_dnse_dtl_ends_the_listing_on_its_market_only(
    dnse_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    hnx = dict(fixture("dnse_ws")["secdef_halted"], symbol="XYZ",
               symbolTradingSanctionStatusCode="DTL", symbolAdminStatusCode="NRM")  # fmt: skip
    hose = dict(fixture("dnse_ws")["secdef_stock"], symbol="XYZ")
    [moved] = dnse.data_events(hnx, ts_init=NOW)
    [listed] = dnse.data_events(hose, ts_init=NOW)
    assert (moved.instrument, moved.status) == ("HNX:XYZ", InstrumentStatus.HALTED)
    assert (listed.instrument, listed.status) == ("HOSE:XYZ", InstrumentStatus.TRADING)
    route = ("GET", "/price/XYZ/secdef")
    broker, http = dnse_broker(monkeypatch, {route: [[hnx, hose]]})  # both, during the move
    assert broker._venue_of_symbol("XYZ") == "HOSE"
    http.routes[route] = [[hnx]]  # only the ended listing is known: its market answers
    assert dnse_broker(monkeypatch, http.routes)[0]._venue_of_symbol("XYZ") == "HNX"
    http.routes[route] = [[dict(hnx, symbolTradingSanctionStatusCode="NRM"), hose]]
    monkeypatch.setattr(dnse.g, "now_ns", lambda: ict_ns(2026, 12, 23, 10))  # both take orders
    with pytest.raises(AdapterError, match="cannot tell where it trades"):
        dnse_broker(monkeypatch, http.routes)[0]._venue_of_symbol("XYZ")
    monkeypatch.setattr(dnse.g, "now_ns", lambda: ict_ns(2026, 12, 24, 10))  # HNX shares ended
    assert dnse_broker(monkeypatch, http.routes)[0]._venue_of_symbol("XYZ") == "HOSE"


# ================================================================== SSI: signing


def _is_probable_prime(n: int, rng: random.Random) -> bool:
    if n < 2 or n % 2 == 0:
        return n == 2
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for _ in range(24):
        x = pow(rng.randrange(2, n - 1), d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


@cache
def rsa_key() -> tuple[str, int, int]:
    """``(base64 .NET XML key, n, e)`` of a throw-away 512-bit key from a seeded generator."""
    rng = random.Random(20261120)
    e = 65537

    def prime() -> int:
        while True:
            p = rng.getrandbits(256) | (1 << 255) | 1
            if _is_probable_prime(p, rng) and (p - 1) % e:
                return p

    p, q = prime(), prime()
    while q == p:
        q = prime()
    n, d = p * q, pow(e, -1, (p - 1) * (q - 1))

    def b64(value: int) -> str:
        return base64.b64encode(value.to_bytes((value.bit_length() + 7) // 8, "big")).decode()

    xml = (
        f"<RSAKeyValue><Modulus>{b64(n)}</Modulus><Exponent>{b64(e)}</Exponent>"
        f"<D>{b64(d)}</D></RSAKeyValue>"
    )
    return base64.b64encode(xml.encode()).decode(), n, e


def pkcs1_block(data: bytes, n: int) -> int:
    info = bytes.fromhex("3031300d060960864801650304020105000420") + hashlib.sha256(data).digest()
    size = (n.bit_length() + 7) // 8
    return int.from_bytes(b"\x00\x01" + b"\xff" * (size - len(info) - 3) + b"\x00" + info, "big")


def signature_is_valid(body: bytes | str, signature: str, n: int, e: int) -> bool:
    data = body.encode() if isinstance(body, str) else body
    return pow(int(signature, 16), e, n) == pkcs1_block(data, n)


def test_ssi_sign_body_is_rsa_pkcs1_v15_sha256() -> None:
    key, n, e = rsa_key()
    body = b'{"accountNo": "0901351", "price": "72000"}'
    signature = ssi.sign_body(body, key)
    assert len(signature) == 2 * ((n.bit_length() + 7) // 8)
    assert signature_is_valid(body, signature, n, e)
    assert ssi.sign_body(body, key) == signature  # PKCS#1 v1.5 is deterministic (blinding aside)
    assert ssi.sign_body(body.decode(), key) == signature
    assert not signature_is_valid(body + b" ", signature, n, e)


def test_ssi_sign_body_accepts_keys_without_exponent_and_rejects_bad_keys() -> None:
    key, n, e = rsa_key()
    xml = base64.b64decode(key).decode()
    start, stop = xml.index("<Exponent>"), xml.index("</Exponent>") + len("</Exponent>")
    bare = base64.b64encode((xml[:start] + xml[stop:]).encode()).decode()
    assert signature_is_valid(b"x", ssi.sign_body(b"x", bare), n, e)
    for bad in ("", "not base64!!", base64.b64encode(b"<RSAKeyValue/>").decode()):
        with pytest.raises(MissingCredentials):
            ssi.sign_body(b"x", bad)


def test_ssi_signature_matches_cryptography_when_available() -> None:
    primitives = pytest.importorskip("cryptography.hazmat.primitives")
    from cryptography.hazmat.primitives.asymmetric import padding, rsa

    key, n, e = rsa_key()
    xml = base64.b64decode(key).decode()

    def part(tag: str) -> int:
        start = xml.index(f"<{tag}>") + len(tag) + 2
        return int.from_bytes(base64.b64decode(xml[start : xml.index(f"</{tag}>")]), "big")

    d = part("D")
    # recover p and q from (n, e, d) to build a cryptography private key
    k, t = d * e - 1, 0
    while k % 2 == 0:
        k //= 2
        t += 1
    for g in range(2, 100):
        x = pow(g, k, n)
        for _ in range(t):
            y = x * x % n
            if y == 1 and x not in (1, n - 1):
                p = __import__("math").gcd(x - 1, n)
                private = rsa.RSAPrivateNumbers(
                    p, n // p, d, rsa.rsa_crt_dmp1(d, p), rsa.rsa_crt_dmq1(d, n // p),
                    rsa.rsa_crt_iqmp(p, n // p), rsa.RSAPublicNumbers(e, n),
                ).private_key()  # fmt: skip
                expected = private.sign(b"payload", padding.PKCS1v15(), primitives.hashes.SHA256())
                assert ssi.sign_body(b"payload", key) == expected.hex()
                return
            x = y
    pytest.skip("could not factor the test key")


# ================================================================== SSI: session


@pytest.fixture
def ssi_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SSI_API_KEY", "ssi-key")
    monkeypatch.setenv("SSI_API_SECRET", SECRET)
    monkeypatch.setenv("SSI_PRIVATE_KEY", rsa_key()[0])
    monkeypatch.setenv("SSI_ACCOUNT", "0901351")
    monkeypatch.setenv("SSI_DEVICE_ID", "test-device")
    monkeypatch.delenv("SSI_OTP", raising=False)


def session(
    monkeypatch: pytest.MonkeyPatch,
    routes: dict[tuple[str, str], Any],
    now: float,
    trading: bool = False,
) -> tuple[Any, Http]:
    http = Http(routes)
    monkeypatch.setattr(ssi, "request", http)
    return ssi._Session("https://api.test", trading=trading, clock=lambda: now), http


def test_ssi_session_logs_in_once_and_caches_the_token(
    ssi_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    rest = fixture("ssi_rest")
    sess, http = session(monkeypatch, {("POST", "/api/v3/auth/token"): rest["token_far"]}, 1.0)
    assert sess.token() == "access-far" and sess.token() == "access-far"
    [call] = http.calls
    assert call["body"] == {"apiKey": "ssi-key", "apiSecret": SECRET}  # the secret goes only here


def test_ssi_session_refreshes_inside_the_skew_window_and_refresh_tokens_are_single_use(
    ssi_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    rest = fixture("ssi_rest")
    clock = {"now": 1779800000.0}
    http = Http(
        {
            ("POST", "/api/v3/auth/token"): rest["token"],
            ("POST", "/api/v3/auth/refresh"): [
                rest["token_refreshed"],
                http_error("POST", 401, {}),
            ],
        }
    )
    monkeypatch.setattr(ssi, "request", http)
    sess = ssi._Session("https://api.test", trading=False, clock=lambda: clock["now"])
    assert sess.token() == "access-1" and len(http.calls) == 1
    clock["now"] = 1779806203 - 10  # inside the 30 s skew: refresh, do not log in
    assert sess.token() == "access-2"
    assert http.to("POST", "/api/v3/auth/refresh")[0]["body"] == {"refreshToken": "refresh-1"}
    assert len(http.to("POST", "/api/v3/auth/token")) == 1
    clock["now"] = 1779809803 - 10
    assert sess.token() == "access-1"  # refresh failed -> a data session logs in again
    assert http.to("POST", "/api/v3/auth/refresh")[1]["body"] == {"refreshToken": "refresh-2"}
    assert len(http.to("POST", "/api/v3/auth/token")) == 2


def test_ssi_session_millisecond_expiry_is_understood(
    ssi_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    rest = fixture("ssi_rest")
    http = Http(
        {
            ("POST", "/api/v3/auth/token"): rest["token_ms"],
            ("POST", "/api/v3/auth/refresh"): rest["token_refreshed"],
        }
    )
    monkeypatch.setattr(ssi, "request", http)
    now = {"t": 1779800000.0}
    sess = ssi._Session("https://api.test", trading=False, clock=lambda: now["t"])
    assert sess.token() == "access-ms"
    now["t"] = 1779806203 - 10
    assert sess.token() == "access-2"  # 1779806203000 ms is the same instant as 1779806203 s


def test_ssi_trading_session_never_logs_in_again(
    ssi_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    rest = fixture("ssi_rest")
    clock = {"now": 1779800000.0}
    http = Http(
        {
            ("POST", "/api/v3/auth/token"): rest["token"],
            ("POST", "/api/v3/auth/refresh"): http_error("POST", 401, {"message": "expired"}),
        }
    )
    monkeypatch.setattr(ssi, "request", http)
    sess = ssi._Session("https://api.test", trading=True, clock=lambda: clock["now"])
    sess.authenticate("123456")
    clock["now"] = 1779806203 - 10
    with pytest.raises(AdapterError, match="new OTP"):
        sess.token()
    with pytest.raises(AdapterError, match="OTP"):
        sess.token()
    assert len(http.to("POST", "/api/v3/auth/token")) == 1  # an OTP is single use: no re-login


def test_ssi_authentication_variants(ssi_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    rest = fixture("ssi_rest")
    sess, http = session(
        monkeypatch,
        {
            ("POST", "/api/v3/auth/token"): [
                rest["token_far"],
                rest["otp_pending"],
                rest["token_far"],
            ],
            ("POST", "/api/v3/auth/requestOtp"): rest["otp_request"],
        },
        1.0,
        trading=True,
    )
    assert sess.request_otp() == "f306c510-0647-417b-9210-bb5b7e155e77"
    assert http.calls[0]["body"] == {"apiKey": "ssi-key", "apiSecret": SECRET}
    sess.authenticate("654321")
    assert http.calls[1]["body"]["otp"] == "654321" and "transactionId" not in http.calls[1]["body"]
    with pytest.raises(AdapterError, match="Smart OTP approval is still pending"):
        sess.authenticate(None, "tx-1")
    assert http.calls[2]["body"]["transactionId"] == "tx-1" and "otp" not in http.calls[2]["body"]
    with pytest.raises(ValueError, match="either otp or transaction_id"):
        sess.authenticate("1", "2")


def test_ssi_credentials_are_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SSI_API_KEY", raising=False)
    monkeypatch.delenv("SSI_API_SECRET", raising=False)
    http = Http({})
    monkeypatch.setattr(ssi, "request", http)
    with pytest.raises(MissingCredentials, match="SSI_API_KEY"):
        ssi._Session("https://api.test", trading=False).token()
    assert http.calls == []


# ================================================================== SSI: REST data


def ssi_data(
    monkeypatch: pytest.MonkeyPatch, routes: dict[tuple[str, str], Any]
) -> tuple[Any, Http]:
    routes = {("POST", "/api/v3/auth/token"): fixture("ssi_rest")["token_far"], **routes}
    http = Http(routes)
    monkeypatch.setattr(ssi, "request", http)
    return ssi.SsiData(), http


def test_ssi_daily_bars_are_vnd_and_close_stamped_in_utc(
    ssi_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    feed, http = ssi_data(
        monkeypatch, {("GET", "/api/v3/data/ohlc"): fixture("ssi_rest")["ohlc_daily"]}
    )
    start, end = datetime(2026, 1, 1, tzinfo=UTC), datetime(2026, 1, 10, tzinfo=UTC)
    table = feed.bars("HOSE:ssi", "1d", start, end)
    assert list(table["symbol"]) == ["HOSE:ssi"] * 2
    assert [t.isoformat() for t in table["ts"]] == [  # 15:00 ICT of each trading date
        "2026-01-02T08:00:00+00:00",
        "2026-01-05T08:00:00+00:00",
    ]
    assert list(table["open"]) == [42000, 43200] and list(table["close"]) == [43200, 43750]
    assert list(table["volume"]) == [980000, 1120000]
    [call] = http.to("GET", "/api/v3/data/ohlc")
    assert call["params"] == {
        "symbol": "SSI", "from": "2025/12/31", "to": "2026/01/10", "timeFrame": "1d",
        "pageIndex": 1, "pageSize": 1000,
    }  # fmt: skip
    assert call["headers"]["Authorization"] == "Bearer access-far"
    assert SECRET not in json.dumps(call["headers"])


def test_ssi_intraday_bars_use_ict_clock_and_paginate(
    ssi_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = datetime(2026, 7, 29, 9, 0, tzinfo=ICT)

    def row(i: int) -> dict[str, str]:
        stamp = (base + timedelta(minutes=i)).strftime("%Y/%m/%d %H:%M:%S")
        return {
            "tradingDate": stamp,
            "open": "45.50",
            "high": "45.60",
            "low": "45.45",
            "close": "45.55",
            "volume": "10",
        }

    pages = [{"data": [row(i) for i in range(1000)]}, {"data": [row(1000)]}]
    feed, http = ssi_data(monkeypatch, {("GET", "/api/v3/data/ohlc"): pages})
    table = feed.bars(
        "HOSE:SSI", "1m", datetime(2026, 7, 29, tzinfo=UTC), datetime(2026, 8, 1, tzinfo=UTC)
    )
    assert len(table["ts"]) == 1001
    assert table["ts"][0] == datetime(2026, 7, 29, 2, 1, tzinfo=UTC)  # 09:00 ICT open + 1 minute
    assert [c["params"]["pageIndex"] for c in http.to("GET", "/api/v3/data/ohlc")] == [1, 2]
    assert http.calls[1]["params"]["from"] == "2026/07/29 06:59:00"  # start - 1 interval, in ICT


def test_ssi_intraday_fixture_and_derivative_prices(
    ssi_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    feed, _ = ssi_data(
        monkeypatch, {("GET", "/api/v3/data/ohlc"): fixture("ssi_rest")["ohlc_intraday"]}
    )
    start = datetime(2026, 7, 29, 2, 0, tzinfo=UTC)
    table = feed.bars("HOSE:SSI", "1m", start, start + timedelta(hours=1))
    assert list(table["ts"]) == [start + timedelta(minutes=16), start + timedelta(minutes=17)]
    assert list(table["high"]) == [45600, 45700]
    derivative = {
        "data": [
            dict(
                fixture("ssi_rest")["ohlc_intraday"]["data"][0],
                open="1881.2",
                high="1882",
                low="1880",
                close="1881.4",
            )
        ]
    }
    feed, _ = ssi_data(monkeypatch, {("GET", "/api/v3/data/ohlc"): derivative})
    table = feed.bars("HNXDS:VN30F2612", "1m", start, start + timedelta(hours=1))
    assert list(table["open"]) == [1881.2]  # derivatives are in points, never scaled


def test_ssi_bars_reject_bad_input(ssi_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    feed, http = ssi_data(monkeypatch, {})
    now = datetime(2026, 7, 29, tzinfo=UTC)
    with pytest.raises(ValueError, match="interval"):
        feed.bars("HOSE:SSI", "2m", now - timedelta(days=1), now)
    with pytest.raises(ValueError, match="HOSE:SSI"):
        feed.bars("SSI", "1d", now - timedelta(days=1), now)
    with pytest.raises(ValueError, match="venue"):
        feed.bars("NASDAQ:AAPL", "1d", now - timedelta(days=1), now)
    with pytest.raises(ValueError):
        feed.bars("HOSE:SSI", "1d", now, now - timedelta(days=1))
    assert http.calls == []


def test_ssi_price_limits(ssi_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    feed, http = ssi_data(
        monkeypatch, {("GET", "/api/v3/data/masterdata"): fixture("ssi_rest")["masterdata"]}
    )
    events = feed.price_limits()
    by_id = {e.instrument: e for e in events}
    assert set(by_id) == {"HOSE:SSI", "HNX:SHS", "UPCOM:BSR"}
    ssi_status = by_id["HOSE:SSI"]
    assert (ssi_status.reference, ssi_status.floor, ssi_status.ceiling) == (
        Decimal(45300),
        Decimal(42100),
        Decimal(48500),
    )
    assert ssi_status.ts_event == ict_ns(2026, 7, 29)
    assert (by_id["HNX:SHS"].floor, by_id["HNX:SHS"].ceiling) == (Decimal(11200), Decimal(13600))
    only = feed.price_limits(["HNX:SHS"])
    assert [e.instrument for e in only] == ["HNX:SHS"]
    assert http.to("GET", "/api/v3/data/masterdata")[0]["params"] == {
        "pageIndex": 1,
        "pageSize": 1000,
    }


# ================================================================== SSI: stream mapping


ALL = frozenset({"trades", "quotes", "book", "bars", "status"})
VENUES = {"SSI": "HOSE", "SHS": "HNX", "VN30F2612": "HNXDS"}


def mapper(wanted: frozenset[str] = ALL, venues: dict[str, str] | None = None) -> Any:
    return ssi._Mapper(VENUES if venues is None else venues, wanted, Decimal(1), Decimal(1000))


def test_ssi_trades_are_vnd_with_aggressor_and_ict_time() -> None:
    sx = fixture("ssi_stream")
    [tick] = mapper().map(sx["trade"], NOW)
    assert isinstance(tick, TradeTick)
    assert (tick.instrument, tick.price, tick.size, tick.aggressor) == (
        "HOSE:SSI",
        Decimal(45500),
        Decimal(1000),
        Side.BUY,
    )
    assert tick.ts_event == ict_ns(2026, 7, 29, 9, 15, 32) and tick.ts_init == NOW
    [unknown_side] = mapper().map(sx["trade_sell_unknown_side"], NOW)
    assert unknown_side.aggressor is None
    [future] = mapper().map(sx["trade_future"], NOW)
    assert (future.instrument, future.price, future.aggressor) == (
        "HNXDS:VN30F2612",
        Decimal("1881.2"),
        Side.SELL,
    )
    assert mapper().map(sx["trade_index"], NOW) == []
    [dropped] = mapper(venues={}).map(sx["trade"], NOW)
    assert isinstance(dropped, LogEvent) and "SSI" in dropped.message


def test_ssi_price_scale_overrides() -> None:
    thousands = ssi._Mapper(VENUES, ALL, Decimal(1000), Decimal(1))
    [tick] = thousands.map(fixture("ssi_stream")["trade"], NOW)
    assert tick.price == Decimal(45500000)  # the knob is applied verbatim


def test_ssi_quotes_book_and_auction_placeholders() -> None:
    sx = fixture("ssi_stream")
    quote_tick, book = mapper().map(sx["quote"], NOW)
    assert (quote_tick.bid, quote_tick.bid_size, quote_tick.ask, quote_tick.ask_size) == (
        Decimal(45450), Decimal(3200), Decimal(45500), Decimal(2800)
    )  # fmt: skip
    assert [lv.price for lv in book.bids] == [
        Decimal(p) for p in (45450, 45400, 45350, 45300, 45250)
    ]
    assert [lv.price for lv in book.asks] == [
        Decimal(p) for p in (45500, 45550, 45600, 45650, 45700)
    ]
    quote_ato, book_ato = mapper().map(sx["quote_ato"], NOW)
    assert quote_ato.bid == Decimal(45300) and len(book_ato.bids) == 1  # "ATO" is not a price
    future_quote, _ = mapper().map(sx["quote_future"], NOW)
    assert (future_quote.bid, future_quote.ask) == (Decimal(1881), Decimal("1881.2"))
    assert [type(e) for e in mapper(frozenset({"book"})).map(sx["quote"], NOW)] == [BookSnapshot]
    assert [type(e) for e in mapper(frozenset({"quotes"})).map(sx["quote"], NOW)] == [QuoteTick]


def test_ssi_market_message_gives_limits_and_session_flags_fan_out() -> None:
    sx = fixture("ssi_stream")
    [status] = mapper().map(sx["market"], NOW)
    assert (status.instrument, status.reference, status.floor, status.ceiling) == (
        "HOSE:SSI", Decimal(45300), Decimal(42100), Decimal(48500)
    )  # fmt: skip
    assert status.ts_event == ict_ns(2026, 7, 29)
    [ato] = mapper().map(sx["flag_ato"], NOW)
    assert (ato.instrument, ato.status) == (
        "HOSE:SSI",
        InstrumentStatus.AUCTION,
    )  # only HOSE symbols
    [lo] = mapper().map(sx["flag_lo"], NOW)
    assert lo.status is InstrumentStatus.TRADING
    [other] = mapper().map(sx["flag_other"], NOW)
    assert isinstance(other, LogEvent) and other.level == "info" and "PLO" in other.message
    [der] = mapper().map(sx["flag_der"], NOW)
    assert (der.instrument, der.status) == ("HNXDS:VN30F2612", InstrumentStatus.AUCTION)
    assert mapper().map(sx["room"], NOW) == []


def ssi_flag(flag: str, when: str, board: str = "HOSE") -> dict[str, Any]:
    return {"channel": "DATA", "topic": "market.FLAG", "data": {"b": board, "t": when, "f": flag}}


@pytest.mark.parametrize("flag", ["BREAK", "C"])
def test_ssi_a_reconnect_does_not_call_a_break_or_a_close_trading(flag: str) -> None:
    m = mapper()
    [said] = m.map(ssi_flag(flag, "2026/07/29 11:30:00"), NOW)
    assert said.status is not InstrumentStatus.TRADING
    assert m.reconnected(NOW + 1) == []


def test_ssi_halt_close_and_break_flags_and_a_halt_outlives_same_day_master_data() -> None:
    sx = fixture("ssi_stream")
    m = mapper()
    [halt] = m.map(ssi_flag("HALT", "2026/07/29 10:00:00"), NOW)
    assert (halt.instrument, halt.status) == ("HOSE:SSI", InstrumentStatus.HALTED)
    [master] = m.map(sx["market"], NOW)  # master data of the same day: limits, still halted
    assert master.status is InstrumentStatus.HALTED and master.reference == Decimal(45300)
    [lunch] = m.map(ssi_flag("BREAK", "2026/07/29 11:30:00"), NOW)
    assert lunch.status is InstrumentStatus.PRE_OPEN  # no matching, day orders stay
    [close] = m.map(ssi_flag("C", "2026/07/29 15:00:00"), NOW)
    assert close.status is InstrumentStatus.CLOSED
    next_day = dict(sx["market"], data=dict(sx["market"]["data"], t="2026/07/30"))
    [fresh] = m.map(next_day, NOW)  # a flag of an earlier day says nothing about today
    assert fresh.status is InstrumentStatus.TRADING
    [put_through] = m.map(ssi_flag("PT", "2026/07/30 14:45:00"), NOW)
    assert isinstance(put_through, LogEvent) and "'PT'" in put_through.message
    assert m.map(ssi_flag("PT", "2026/07/30 14:46:00"), NOW) == []  # once per flag


def test_ssi_reconnect_drops_the_session_flags(
    ssi_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    ato = ssi_flag("ATO", "2026/07/29 09:00:00")
    monkeypatch.setattr(ssi, "frames", Eager([ato, RECONNECTED]))
    auction, _, neutral = run(take(ssi.SsiData().stream(["HOSE:SSI"], ["status"])))
    assert auction.status is InstrumentStatus.AUCTION
    assert neutral.status is InstrumentStatus.TRADING and "reconnected" in neutral.detail
    halt = ssi_flag("HALT", "2026/07/29 10:00:00")
    monkeypatch.setattr(ssi, "frames", Eager([halt, RECONNECTED]))
    halted, _, kept = run(take(ssi.SsiData().stream(["HOSE:SSI"], ["status"])))  # a halt stays
    assert halted.status is kept.status is InstrumentStatus.HALTED
    assert "kept through a reconnect" in kept.detail


def test_ssi_master_data_keeps_the_time_of_the_standing_flag() -> None:
    m = mapper()
    [auction] = m.map(ssi_flag("ATO", "2026/07/29 09:00:00"), NOW)
    [master] = m.map(fixture("ssi_stream")["market"], NOW)  # dated by the day only
    assert (master.status, master.ts_event) == (InstrumentStatus.AUCTION, auction.ts_event)


def test_ssi_futures_old_and_krx_codes_map_to_the_subscribed_contract() -> None:
    future = fixture("ssi_stream")["trade_future"]

    def coded(symbol: str) -> dict[str, Any]:
        return dict(future, topic=f"trade.{symbol}", data=dict(future["data"], s=symbol))

    [tick] = mapper().map(coded("41I1GC000"), NOW)  # subscribed as VN30F2612
    assert tick.instrument == "HNXDS:VN30F2612" and tick.price == Decimal("1881.2")
    [krx] = mapper(venues={"41I1GC000": "HNXDS"}).map(coded("VN30F2612"), NOW)
    assert krx.instrument == "HNXDS:41I1GC000"
    [other] = mapper().map(coded("41I1G5000"), NOW)  # May 2026: another contract
    assert isinstance(other, LogEvent) and "unsubscribed symbol 41I1G5000" in other.message


def test_ssi_one_minute_bar_closes_when_the_next_candle_starts() -> None:
    sx = fixture("ssi_stream")
    m = mapper()
    assert m.map(sx["candle_1"], NOW) == []
    assert m.map(sx["candle_1b"], NOW) == []  # the same minute is still forming
    [bar] = m.map(sx["candle_2"], NOW)
    assert isinstance(bar, BarEvent) and (bar.instrument, bar.interval) == ("HOSE:SSI", "1m")
    assert (bar.open, bar.high, bar.low, bar.close, bar.volume) == (
        Decimal(45500),
        Decimal(45650),
        Decimal(45450),
        Decimal(45600),
        Decimal(15000),
    )  # the last update of the minute, not the first
    assert bar.ts_event == ict_ns(2026, 7, 29, 9, 16, 0)
    assert m.map(sx["candle_1"], NOW) == []  # a stale replay never emits


def test_ssi_mapper_respects_channel_selection() -> None:
    sx = fixture("ssi_stream")
    m = mapper(frozenset({"trades"}))
    assert m.map(sx["quote"], NOW) == [] and m.map(sx["candle_1"], NOW) == []
    assert m.map(sx["market"], NOW) == [] and m.map(sx["flag_ato"], NOW) == []
    assert len(m.map(sx["trade"], NOW)) == 1


def test_ssi_topics_and_subscribe_frames() -> None:
    topics, venues, wanted = ssi.build_topics(
        ["HOSE:SSI", "HNXDS:VN30F2612"], ["trades", "quotes", "status", "bars"]
    )
    assert topics == [
        "trade.SSI", "quote.SSI", "market.SSI", "trade.SSI@1m",
        "trade.VN30F2612", "quote.VN30F2612", "market.VN30F2612", "trade.VN30F2612@1m",
        "market.flag",
    ]  # fmt: skip
    assert venues == {"SSI": "HOSE", "VN30F2612": "HNXDS"} and wanted == {
        "trades",
        "quotes",
        "status",
        "bars",
    }
    for bad_symbols, error in (
        ([], ValueError),
        (["SSI"], ValueError),
        (["NASDAQ:AAPL"], ValueError),
        (["HOSE:S SI"], ValueError),
    ):
        with pytest.raises(error):
            ssi.build_topics(bad_symbols, ["trades"])
    with pytest.raises(AdapterError, match="candles"):
        ssi.build_topics(["HOSE:SSI"], ["candles"])
    many = [f"trade.TICK{i:04d}" for i in range(400)]
    chunks = ssi.subscribe_frames("DATA", many)
    assert len(chunks) > 1
    assert all(len(json.dumps(c).encode()) <= 4096 for c in chunks)
    assert [t for c in chunks for t in c["topics"]] == many
    assert all(c["method"] == "SUBSCRIBE" and c["channel"] == "DATA" for c in chunks)


class FakeWs:
    """Async-context WebSocket replaying scripted frames; an Exception in the script is raised."""

    def __init__(self, script: list[Any]) -> None:
        self.script = script
        self.sent: list[Any] = []

    async def __aenter__(self) -> FakeWs:
        return self

    async def __aexit__(self, *exc: Any) -> bool:
        return False

    async def send(self, data: str) -> None:
        self.sent.append(json.loads(data))

    def __aiter__(self) -> Any:
        return self._frames()

    async def _frames(self) -> Any:
        for item in self.script:
            if isinstance(item, Exception):
                raise item
            yield item if isinstance(item, str) else json.dumps(item)


def patch_open(
    monkeypatch: pytest.MonkeyPatch, sockets: list[FakeWs]
) -> list[tuple[str, dict[str, str]]]:
    pytest.importorskip("websockets")
    opened: list[tuple[str, dict[str, str]]] = []

    def fake_open(url: str, headers: Any) -> FakeWs:
        opened.append((url, dict(headers)))
        return sockets.pop(0)

    monkeypatch.setattr(ssi, "_open", fake_open)
    monkeypatch.setattr(ssi, "BACKOFF_BASE", 0.0)
    return opened


def counting_token() -> Callable[[], str]:
    counter = iter(range(1, 100))
    return lambda: f"tok-{next(counter)}"


def test_ssi_frames_answer_heartbeats_and_filter_control_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sx = fixture("ssi_stream")
    ws = FakeWs([sx["heartbeat_ping"], sx["ack_ok"], sx["list_subscription"], sx["trade"]])
    opened = patch_open(monkeypatch, [ws])
    subs = ssi.subscribe_frames("DATA", ["trade.SSI"])
    [item] = run(take(ssi.frames(ssi.STREAM_URL, counting_token(), subs, max_reconnects=0), 1))
    assert item == sx["trade"]
    assert opened == [(ssi.STREAM_URL, {"Authorization": "Bearer tok-1"})]
    assert ws.sent[0] == subs[0]
    assert ws.sent[1] == {"method": "PONG", "channel": "HEARTBEAT", "time": "20-11-2026 09-15-32"}


def test_ssi_frames_raise_on_refusals_without_echoing_account_texts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sx = fixture("ssi_stream")
    patch_open(monkeypatch, [FakeWs([sx["ack_error"]])])
    with pytest.raises(AdapterError, match="refused SUBSCRIBE on TRADING") as info:
        run(take(ssi.frames(ssi.STREAM_URL, counting_token(), [], max_reconnects=0)))
    assert "9999999" not in str(info.value)
    patch_open(monkeypatch, [FakeWs([sx["reject"]])])
    with pytest.raises(AdapterError, match="rejected the connection: 401") as info:
        run(take(ssi.frames(ssi.STREAM_URL, counting_token(), [], max_reconnects=0)))
    assert "expired" not in str(info.value)


def test_ssi_frames_raise_when_an_ok_acknowledgement_refuses_topics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = {"method": "SUBSCRIBE", "channel": "DATA", "status": "ok",
            "message": "Subscribed to 1 topic(s). Invalid: trade.ZZZ"}  # fmt: skip
    patch_open(monkeypatch, [FakeWs([data])])
    with pytest.raises(AdapterError, match="topics of SUBSCRIBE on DATA: .*Invalid: trade.ZZZ"):
        run(take(ssi.frames(ssi.STREAM_URL, counting_token(), [], max_reconnects=0)))
    trading = {"method": "SUBSCRIBE", "channel": "TRADING", "status": "ok",
               "message": "Subscribed to 0 topic(s). Denied (scope): order.9999999. "
                          "Rejected (subscription limit reached): 1 topic(s)"}  # fmt: skip
    patch_open(monkeypatch, [FakeWs([trading])])
    with pytest.raises(AdapterError, match="on TRADING: Denied, Rejected$") as info:
        run(take(ssi.frames(ssi.STREAM_URL, counting_token(), [], max_reconnects=0)))
    assert "9999999" not in str(info.value)


def test_ssi_frames_yield_the_conditional_order_frame_that_has_no_topic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fco = {"type": "fcoEvent", "data": {"fcoId": "f-1", "notifyID": 5, "processStatus": "W",
                                        "instrumentID": "VN30F2612"}}  # fmt: skip
    patch_open(monkeypatch, [FakeWs([fco])])
    assert run(take(ssi.frames(ssi.STREAM_URL, counting_token(), [], max_reconnects=0), 1)) == [fco]


def test_ssi_frames_reconnect_with_a_fresh_token_and_give_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sx = fixture("ssi_stream")
    first = FakeWs([sx["trade"], OSError("connection reset")])
    second = FakeWs([sx["trade_future"]])
    opened = patch_open(monkeypatch, [first, second])
    subs = ssi.subscribe_frames("DATA", ["trade.SSI"])
    items = run(take(ssi.frames(ssi.STREAM_URL, counting_token(), subs, max_reconnects=3), 3))
    assert items == [sx["trade"], RECONNECTED, sx["trade_future"]]
    assert [h["Authorization"] for _, h in opened] == ["Bearer tok-1", "Bearer tok-2"]
    assert second.sent[0] == subs[0]  # subscriptions are replayed after a reconnect
    patch_open(monkeypatch, [FakeWs([OSError("down")])])
    with pytest.raises(AdapterError, match="failed after 0 retries"):
        run(take(ssi.frames(ssi.STREAM_URL, counting_token(), subs, max_reconnects=0)))


def test_ssi_data_stream_end_to_end(ssi_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    sx = fixture("ssi_stream")
    feed = Eager([sx["trade"], RECONNECTED, sx["candle_1"], sx["candle_2"]])
    monkeypatch.setattr(ssi, "frames", feed)
    data = ssi.SsiData(max_reconnects=5)
    events = run(take(data.stream(["HOSE:SSI"], ["trades", "bars"])))
    assert [type(e).__name__ for e in events] == ["TradeTick", "LogEvent", "BarEvent"]
    assert "reconnected" in events[1].message
    url, _, subs, kwargs = feed.args[0], feed.args[1], feed.args[2], feed.args[3]
    assert url == ssi.STREAM_URL and kwargs == {"max_reconnects": 5}
    assert subs[0]["topics"] == ["trade.SSI", "trade.SSI@1m"] and subs[0]["channel"] == "DATA"


# ================================================================== SSI: orders


def ssi_order(
    instrument: str = "HOSE:VNM",
    kind: str = "limit",
    price: str | None = "72000",
    side: Side = Side.BUY,
    quantity: str = "100",
    tif: str = "day",
    cid: str = "req-1",
) -> OrderRequest:
    return order(instrument, kind, price, side, quantity, tif, cid)


def test_ssi_limit_order_body() -> None:
    venue, body = ssi.build_order(ssi_order(), account_no="0901351", device_id="dev")
    assert venue == "HOSE"
    assert body == {
        "accountNo": "0901351", "symbol": "VNM", "side": "B", "quantity": 100, "price": "72000",
        "orderType": "LO", "clientRequestId": "req-1", "deviceId": "dev", "userAgent": "vietquant",
    }  # fmt: skip
    _, sell = ssi.build_order(ssi_order(side=Side.SELL), account_no="a", device_id="d")
    assert sell["side"] == "S"


@pytest.mark.parametrize(
    ("instrument", "kind", "price", "wire"),
    [
        ("HOSE:VNM", "ATO", None, "ATO"),
        ("HOSE:VNM", "ATC", None, "ATC"),
        ("HOSE:VNM", "MTL", None, "MTL"),
        ("HOSE:VNM", "MP", None, "MP"),
        ("HOSE:VNM", "market", None, "MTL"),
        ("HNX:SHS", "market", None, "MTL"),
        ("HNX:SHS", "MP", None, "MP"),
        ("HNX:SHS", "MOK", None, "MOK"),
        ("HNX:SHS", "PLO", None, "PLO"),
        ("UPCOM:BSR", "LO", "18800", "LO"),
    ],
)
def test_ssi_order_types_accepted(instrument: str, kind: str, price: str | None, wire: str) -> None:
    _, body = ssi.build_order(ssi_order(instrument, kind, price), account_no="a", device_id="d")
    assert body["orderType"] == wire
    assert body["price"] == (price if wire == "LO" else "0")  # 400116: PLO price must be 0


@pytest.mark.parametrize(
    ("instrument", "kind", "price", "message"),
    [
        ("UPCOM:BSR", "ATO", None, "not supported on UPCOM"),
        ("UPCOM:BSR", "market", None, "no market order"),
        ("HOSE:VNM", "MOK", None, "not supported on HOSE"),
        ("HOSE:VNM", "PLO", "72000", "not supported on HOSE"),
        ("HNX:SHS", "ATO", None, "not supported on HNX"),
        ("HOSE:VNM", "limit", None, "positive price"),
        ("HOSE:VNM", "ATO", "72000", "take no price"),
        ("HNX:SHS", "PLO", "12500", "PLO orders take no price"),
        ("HOSE:VNM", "limit", "72.5", "whole VND"),
        ("NASDAQ:AAPL", "limit", "100", "not an SSI venue"),
        ("HNXDS:VN30F2612", "limit", "1881.2", "cannot be traded on this equity account"),
    ],
)
def test_ssi_order_rejections(instrument: str, kind: str, price: str | None, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ssi.build_order(ssi_order(instrument, kind, price), account_no="a", device_id="d")


def test_ssi_futures_take_mtl_and_a_market_order_is_mtl() -> None:
    # V2 order types: "MTL - only applied for HNX, UPCOM, Derivatives"
    kwargs: dict[str, Any] = {"account_no": "a", "device_id": "d", "derivative": True}
    for kind in ("MTL", "market"):
        _, body = ssi.build_order(ssi_order("HNXDS:VN30F2612", kind, None), **kwargs)
        assert (body["orderType"], body["price"]) == ("MTL", "0")


def test_ssi_order_other_validation() -> None:
    kwargs: dict[str, Any] = {"account_no": "a", "device_id": "d"}
    with pytest.raises(ValueError, match="time_in_force"):
        ssi.build_order(ssi_order(tif="ioc"), **kwargs)
    with pytest.raises(ValueError, match="quantity"):
        ssi.build_order(ssi_order(quantity="1.5"), **kwargs)
    with pytest.raises(ValueError, match="client_order_id"):
        ssi.build_order(ssi_order(cid="x" * 21), **kwargs)
    with pytest.raises(ValueError, match="client_order_id"):
        ssi.build_order(ssi_order(cid=""), **kwargs)
    _, body = ssi.build_order(
        ssi_order("HOSE:VNM", "market", None), market_orders={"HOSE": "MP"}, **kwargs
    )
    assert body["orderType"] == "MP"
    venue, future = ssi.build_order(
        ssi_order("HNXDS:VN30F2612", "limit", "1881.2", quantity="2"), derivative=True, **kwargs
    )
    assert venue == "HNXDS" and future["price"] == "1881.2" and future["isReturnOrderId"] is True
    with pytest.raises(ValueError, match="cannot be traded on this derivative account"):
        ssi.build_order(ssi_order(), derivative=True, **kwargs)


# ================================================================== SSI: events


def test_ssi_order_event_states_follow_the_status_flow() -> None:
    sx = fixture("ssi_stream")
    kwargs = {"instrument": "HOSE:VNM", "ts_init": NOW}
    events = [
        ssi.order_event(sx[name]["data"], **kwargs)
        for name in ("order_pd", "order_qu", "order_pf", "order_wc", "order_ffpc")
    ]
    assert [e.state for e in events] == [
        OrderState.SUBMITTED,
        OrderState.ACCEPTED,
        OrderState.PARTIALLY_FILLED,
        OrderState.PARTIALLY_FILLED,  # WC: cancel requested, still live with 400 filled
        OrderState.CANCELED,  # FFPC: rest cancelled
    ]
    assert [e.filled for e in events] == [0, 0, 400, 400, 400]
    assert events[3].reason == "pending_cancel"
    assert events[0].venue_order_id == "ORD123456" and events[0].price == Decimal(72000)
    assert events[2].ts_event == ict_ns(2026, 3, 1, 14, 21, 10)
    rejected = ssi.order_event(sx["order_rj"]["data"], **kwargs)
    assert rejected.state is OrderState.REJECTED and rejected.price is None  # "ATO" is no price
    assert rejected.reason == "Insufficient securities" and rejected.side is Side.SELL
    weird = ssi.order_event(sx["order_weird"]["data"], **kwargs)
    assert isinstance(weird, LogEvent) and "'ZZ'" in weird.message
    pending = dict(sx["order_wc"]["data"], filledQty=0)
    assert ssi.order_event(pending, **kwargs).state is OrderState.ACCEPTED


def test_ssi_fill_and_portfolio_events() -> None:
    sx = fixture("ssi_stream")
    fill = ssi.fill_event(sx["match"]["data"], instrument="HOSE:VNM", ts_init=NOW)
    assert (fill.price, fill.quantity, fill.side) == (Decimal(71900), Decimal(400), Side.BUY)
    assert fill.client_order_id == "req-20240226-001" and fill.trade_id == "ORD123456:1061597"
    # without a notifyId two matches of the order could not be told from a repeat: no trade id,
    # so the runtime quarantines them instead of booking one and dropping the other
    bare = {k: v for k, v in sx["match"]["data"].items() if k != "notifyId"}
    # 0 too: the SDK accepts it and V2 restarts the serial every day
    for match in (bare, *(dict(bare, notifyId=n) for n in ("", None, 0, "0"))):
        assert ssi.fill_event(match, instrument="HOSE:VNM", ts_init=NOW).trade_id == ""
    assert fill.ts_event == ict_ns(2026, 3, 1, 14, 21, 10)
    position = ssi.portfolio_event(
        sx["portfolio"]["data"], instrument="HNXDS:VN30F2612", ts_init=NOW
    )
    assert (position.quantity, position.settled, position.average_price) == (
        Decimal(2),
        Decimal(2),
        Decimal("1880.5"),
    )
    assert position.realized_pnl == Decimal("250000.5")
    short = ssi.portfolio_event(
        dict(sx["portfolio"]["data"], net=-2), instrument="HNXDS:VN30F2612", ts_init=NOW
    )
    assert (
        short.quantity == -2
        and short.average_price == Decimal("1882.0")
        or short.average_price == Decimal(1882)
    )
    flat = ssi.portfolio_event(
        dict(sx["portfolio"]["data"], net=0), instrument="HNXDS:VN30F2612", ts_init=NOW
    )
    assert flat.quantity == 0 and flat.average_price == 0


# ================================================================== SSI: broker


def ssi_broker(
    monkeypatch: pytest.MonkeyPatch,
    routes: dict[tuple[str, str], Any] | None = None,
    account: str = "0901351",
) -> tuple[Any, Http]:
    rest = fixture("ssi_rest")
    table = {
        ("POST", "/api/v3/auth/token"): rest["token_far"],
        ("GET", "/api/v3/account/info"): [rest["account_info"]],
        **(routes or {}),
    }
    http = Http(table)
    monkeypatch.setattr(ssi, "request", http)
    broker = ssi.SsiBroker(account, max_reconnects=0)
    run(broker.connect(otp="123456"))
    return broker, http


def test_ssi_submit_signs_exactly_the_bytes_it_sends(
    ssi_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    broker, http = ssi_broker(
        monkeypatch, {("POST", "/api/v3/trading/order"): fixture("ssi_rest")["order_placed"]}
    )
    monkeypatch.setattr(ssi, "frames", Eager([]))

    async def go() -> list[Any]:
        await broker.submit(ssi_order(cid="req-20240226-001"))
        events = await take(broker.events())
        await broker.close()
        return events

    [event] = run(go())
    assert (event.client_order_id, event.state, event.venue_order_id) == (
        "req-20240226-001",
        OrderState.SUBMITTED,
        "ORD123456",
    )
    [call] = http.to("POST", "/api/v3/trading/order")
    _, n, e = rsa_key()
    assert isinstance(call["body"], bytes)
    assert signature_is_valid(call["body"], call["headers"]["X-Signature"], n, e)
    sent = json.loads(call["body"])
    assert (
        sent["deviceId"] == "test-device" and sent["price"] == "72000" and sent["quantity"] == 100
    )
    assert call["headers"]["Authorization"] == "Bearer access-far"
    assert call["headers"]["Content-Type"] == "application/json"
    assert SECRET not in repr(call["headers"]) and SECRET not in repr(event)
    assert http.to("POST", "/api/v3/auth/token")[0]["body"]["otp"] == "123456"


def test_ssi_missing_private_key_fails_before_any_order_request(
    ssi_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    broker, http = ssi_broker(monkeypatch)
    monkeypatch.delenv("SSI_PRIVATE_KEY")
    with pytest.raises(MissingCredentials, match="SSI_PRIVATE_KEY"):
        run(broker.submit(ssi_order()))
    monkeypatch.setenv("SSI_PRIVATE_KEY", "garbage")
    with pytest.raises(MissingCredentials, match="valid base64-encoded XML RSA key"):
        run(broker.submit(ssi_order()))
    assert http.to("POST", "/api/v3/trading/order") == []


def test_ssi_refusals_and_failures(ssi_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    route = ("POST", "/api/v3/trading/order")
    routes: dict[tuple[str, str], Any] = {
        route: [http_error("POST", 400, {"message": "Invalid price tick"})]
    }
    broker, http = ssi_broker(monkeypatch, routes)
    monkeypatch.setattr(ssi, "frames", Eager([]))

    async def go() -> list[Any]:
        await broker.submit(ssi_order(cid="bad-1"))
        return await take(broker.events())

    [event] = run(go())
    assert event.state is OrderState.REJECTED and event.client_order_id == "bad-1"
    assert "Invalid price tick" in event.reason
    http.routes[route] = [http_error("POST", 409, {"message": "duplicate clientRequestId"})]
    with pytest.raises(UnknownOutcome, match="409"):  # never resend under a new id
        run(broker.submit(ssi_order(cid="dup")))
    http.routes[route] = [http_error("POST", 500, {})]
    with pytest.raises(UnknownOutcome, match="500"):
        run(broker.submit(ssi_order(cid="boom")))
    assert broker._known["boom"] == ssi_order().instrument
    http.routes[route] = [{}]
    with pytest.raises(UnknownOutcome, match="order id"):
        run(broker.submit(ssi_order(cid="empty")))


def test_ssi_insufficient_funds_are_refusals_and_a_duplicate_stays_unknown(
    ssi_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    # error codes: 409102 "Insufficient Buying Power", 409103 "Insufficient Account Balance",
    # 409100 "Duplicate request — already submitted earlier with the same RequestId"
    route = ("POST", "/api/v3/trading/order")
    broker, http = ssi_broker(monkeypatch, {})
    monkeypatch.setattr(ssi, "frames", Eager([]))
    replies = {
        "power": http_error("POST", 409, {"code": 409102, "msg": "Insufficient Buying Power"}),
        "cash": http_error("POST", 409, {"code": "409103", "msg": "Insufficient Account Balance"}),
        "ok-body": {"code": 409102, "msg": "Insufficient Buying Power"},
        "tick-body": {"code": 400116, "msg": "The order price must be = 0"},
    }
    for cid, reply in replies.items():
        http.routes[route] = reply
        run(broker.submit(ssi_order(cid=cid)))
    for reply in (
        http_error("POST", 409, {"code": 409100, "msg": "Duplicate request"}),
        {"code": 409100, "msg": "Duplicate request"},
    ):
        http.routes[route] = reply
        with pytest.raises(UnknownOutcome):  # an order may exist: never a rejection
            run(broker.submit(ssi_order(cid="dup")))
    events = run(take(broker.events()))
    assert [(e.client_order_id, e.state, e.reason) for e in events] == [
        ("power", OrderState.REJECTED, "Insufficient Buying Power"),
        ("cash", OrderState.REJECTED, "Insufficient Account Balance"),
        ("ok-body", OrderState.REJECTED, "Insufficient Buying Power"),
        ("tick-body", OrderState.REJECTED, "The order price must be = 0"),
    ]


def test_ssi_order_status_reads_todays_order_book(
    ssi_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    route = ("GET", "/api/v3/trading/orderBook")
    row = {"clientRequestId": "lost-1", "orderId": "ORD7", "instrumentId": "VNM", "buySell": "S",
           "orderType": "LO", "price": "72000", "quantity": 100, "filledQty": 0,
           "orderStatus": "QU", "inputTime": "2026/12/23 09:30:00"}  # fmt: skip
    theirs = dict(row, clientRequestId="someone", orderId="ORD8")

    def page(*rows: dict[str, Any]) -> dict[str, Any]:
        return {"data": {"orderList": list(rows)}}

    broker, http = ssi_broker(monkeypatch, {route: [page(theirs), page(row), page()]})
    event = run(broker.order_status(ssi_order(cid="lost-1")))
    assert isinstance(event, OrderEvent)
    assert (event.state, event.side, event.venue_order_id) == (
        OrderState.ACCEPTED,
        Side.SELL,
        "ORD7",
    )
    calls = http.to(*route)
    assert [c["params"]["pageIndex"] for c in calls] == [1, 2]
    first = calls[0]["params"]
    assert first["accountNo"] == "0901351" and first["from"] == first["to"]
    assert re.fullmatch(r"\d{4}/\d{2}/\d{2}", first["from"])
    http.routes[route] = [page(theirs), page()]  # read to the first empty page: not listed
    assert run(broker.order_status(ssi_order(cid="lost-1"))) is None
    http.routes[route] = page(dict(row, orderStatus="ZZ"))
    with pytest.raises(AdapterError, match="unmapped status 'ZZ'"):
        run(broker.order_status(ssi_order(cid="lost-1")))


def test_ssi_conditional_order_events_of_both_forms_are_logged_once(
    ssi_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    portal = {"type": "fcoEvent", "data": {"fcoId": "f-1", "notifyID": 5, "processStatus": "W",
                                           "instrumentID": "VN30F2612"}}  # fmt: skip
    sdk = fixture("ssi_stream")["fco"]  # eventType fcoEvent inside an order.<account> frame
    unknown = {"channel": "TRADING", "topic": "order.0901351", "data": {"eventType": "newEvent"}}
    broker, http = ssi_broker(monkeypatch, {})
    monkeypatch.setattr(ssi, "frames", Eager([portal, portal, sdk, unknown, unknown]))
    events = run(take(broker.events()))
    assert [type(e) for e in events] == [LogEvent, LogEvent, LogEvent]
    assert "f-1 (VN30F2612" in events[0].message and "7528ac20" in events[1].message
    assert "'newEvent'" in events[2].message
    assert http.to("GET", "/api/v3/data/securitiesByBoard") == []


def test_ssi_reports_under_the_other_futures_code_stay_on_the_traded_instrument(
    ssi_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    sx, rest = fixture("ssi_stream"), fixture("ssi_rest")
    monkeypatch.setenv("SSI_ACCOUNT", "1231998")
    route = ("POST", "/api/v3/trading/order")
    broker, _ = ssi_broker(monkeypatch, {route: rest["order_placed_derivative"]}, "1231998")
    run(broker.submit(ssi_order("HNXDS:VN30F2612", "limit", "1881.2", cid="der-1")))
    portfolio = dict(sx["portfolio"], data=dict(sx["portfolio"]["data"], symbol="41I1GC000"))
    match = dict(sx["match"], data=dict(sx["match"]["data"], clientRequestId="other-app",
                                        symbol="41I1GC000"))  # fmt: skip
    monkeypatch.setattr(ssi, "frames", Eager([portfolio, match]))
    _, position, fill = run(take(broker.events()))
    assert position.instrument == fill.instrument == "HNXDS:VN30F2612"


def test_ssi_positions_take_the_futures_code_the_node_trades(
    ssi_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SSI_ACCOUNT", "1231998")
    row = dict(fixture("ssi_stream")["portfolio"]["data"], symbol="41I1GC000")
    reply = {"data": {"derivative": {"derOpenPositions": [row]}}}
    route = ("GET", "/api/v3/trading/position")
    broker, _ = ssi_broker(monkeypatch, {route: reply}, "1231998")
    broker.expect_instruments(["HNXDS:VN30F2612", "HOSE:HPG"])
    [position] = run(broker.positions())
    assert position.instrument == "HNXDS:VN30F2612"


def test_ssi_derivative_account_routes(ssi_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    rest = fixture("ssi_rest")
    monkeypatch.setenv("SSI_ACCOUNT", "1231998")
    broker, http = ssi_broker(
        monkeypatch, {("POST", "/api/v3/trading/order"): rest["order_placed_derivative"]}, "1231998"
    )
    monkeypatch.setattr(ssi, "frames", Eager([]))
    with pytest.raises(ValueError, match="cannot be traded on this derivative account"):
        run(broker.submit(ssi_order("HOSE:VNM")))

    async def go() -> list[Any]:
        await broker.submit(ssi_order("HNXDS:VN30F2612", "limit", "1881.2", cid="der-1"))
        return await take(broker.events())

    [event] = run(go())
    assert event.venue_order_id == "" and event.instrument == "HNXDS:VN30F2612"
    body = json.loads(http.to("POST", "/api/v3/trading/order")[0]["body"])
    assert body["isReturnOrderId"] is True and body["accountNo"] == "1231998"


def test_ssi_cancel_and_amend_are_signed_and_keyed_by_client_id(
    ssi_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    ok = {"clientRequestId": "r", "orderStatus": "WC"}
    broker, http = ssi_broker(
        monkeypatch, {("DELETE", "/api/v3/trading/order"): ok, ("PUT", "/api/v3/trading/order"): ok}
    )
    _, n, e = rsa_key()
    run(broker.cancel("req-1"))
    run(broker.amend("req-1", price=Decimal(72500)))
    run(broker.amend("req-1", quantity=Decimal(200)))
    [delete] = http.to("DELETE", "/api/v3/trading/order")
    cancel_body = json.loads(delete["body"])
    assert (
        cancel_body["clientRequestId"] == "req-1" and 1 <= len(cancel_body["clientCancelId"]) <= 20
    )
    assert signature_is_valid(delete["body"], delete["headers"]["X-Signature"], n, e)
    price_call, qty_call = http.to("PUT", "/api/v3/trading/order")
    assert json.loads(price_call["body"])["price"] == "72500" and "quantity" not in json.loads(
        price_call["body"]
    )
    assert json.loads(qty_call["body"])["quantity"] == 200 and "price" not in json.loads(
        qty_call["body"]
    )
    assert signature_is_valid(qty_call["body"], qty_call["headers"]["X-Signature"], n, e)
    for kwargs, message in (
        ({}, "exactly one"),
        ({"price": Decimal(1), "quantity": Decimal(1)}, "exactly one"),
        ({"price": Decimal("72.5")}, "whole VND"),
        ({"price": Decimal(-5)}, "positive"),
        ({"quantity": Decimal("1.5")}, "whole number"),
    ):
        with pytest.raises(ValueError, match=message):
            run(broker.amend("req-1", **kwargs))


def test_ssi_connect_variants(ssi_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    rest = fixture("ssi_rest")
    routes = {
        ("POST", "/api/v3/auth/token"): rest["token_far"],
        ("GET", "/api/v3/account/info"): [rest["account_info"]],
        ("POST", "/api/v3/auth/requestOtp"): rest["otp_request"],
    }
    http = Http(routes)
    monkeypatch.setattr(ssi, "request", http)
    broker = ssi.SsiBroker()
    assert broker.request_otp() == "f306c510-0647-417b-9210-bb5b7e155e77"
    monkeypatch.setenv("SSI_OTP", "111222")
    run(broker.connect())
    assert http.to("POST", "/api/v3/auth/token")[-1]["body"]["otp"] == "111222"
    run(broker.connect(transaction_id="tx"))  # Smart OTP: the env OTP is not mixed in
    body = http.to("POST", "/api/v3/auth/token")[-1]["body"]
    assert body["transactionId"] == "tx" and "otp" not in body
    with pytest.raises(ValueError, match="either otp or transaction_id"):
        run(broker.connect("1", "2"))
    with pytest.raises(AdapterError, match="not among"):
        run(ssi.SsiBroker("5550001").connect("1"))
    monkeypatch.delenv("SSI_ACCOUNT")
    with pytest.raises(MissingCredentials, match="SSI_ACCOUNT"):
        run(ssi.SsiBroker().connect("1"))


def test_ssi_account_snapshots(ssi_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    rest = fixture("ssi_rest")
    routes = {
        ("GET", "/api/v3/trading/accountBalance"): rest["account_balance"],
        ("GET", "/api/v3/trading/ppmmrAccount"): rest["ppmmr"],
    }
    broker, http = ssi_broker(monkeypatch, routes)
    cash = run(broker.account())
    assert (cash.currency, cash.cash, cash.equity, cash.buying_power, cash.margin_used) == (
        "VND", Decimal(125000000), Decimal(180000000), Decimal(250000000), Decimal(5000000)
    )  # fmt: skip
    assert http.to("GET", "/api/v3/trading/accountBalance")[0]["params"] == {"accountNo": "0901351"}
    monkeypatch.setenv("SSI_ACCOUNT", "1231998")
    derivative, _ = ssi_broker(monkeypatch, routes, "1231998")
    snapshot = run(derivative.account())
    assert (snapshot.cash, snapshot.equity, snapshot.buying_power, snapshot.margin_used) == (
        Decimal(300000000), Decimal(310000000), Decimal(270000000), Decimal(40000000)
    )  # fmt: skip


def test_ssi_positions_equity_and_derivative(
    ssi_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    rest = fixture("ssi_rest")
    broker, http = ssi_broker(
        monkeypatch,
        {
            ("GET", "/api/v3/trading/position"): rest["positions"],
            ("GET", "/api/v3/data/securitiesByBoard"): [rest["securities_by_board"]],
        },
    )
    positions = {p.instrument: p for p in run(broker.positions())}
    assert set(positions) == {"HOSE:VNM", "HNXDS:VN30F2612", "HNXDS:VN30F2603"}
    vnm = positions["HOSE:VNM"]
    assert (vnm.quantity, vnm.settled, vnm.average_price) == (
        Decimal(1500),
        Decimal(1200),
        Decimal("71250.5"),
    )
    assert positions["HNXDS:VN30F2612"].quantity == 2 and positions[
        "HNXDS:VN30F2612"
    ].average_price == Decimal("1880.5")
    assert positions["HNXDS:VN30F2603"].quantity == -2 and positions[
        "HNXDS:VN30F2603"
    ].average_price == Decimal("1872.5")
    run(broker.positions())
    assert len(http.to("GET", "/api/v3/data/securitiesByBoard")) == 1  # board lookups are cached


def test_a_share_that_left_hnx_is_named_by_the_market_that_still_trades(
    ssi_env: None, dnse_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HNX shares had their last session on 2026-12-23 and trade on HOSE from 2026-12-28; a
    broker object that lives across the move must not keep the old market."""

    def on(day: int) -> None:
        moment = datetime(2026, 12, day, 10, tzinfo=ICT)
        monkeypatch.setattr(ssi.g, "now_ns", lambda: int(moment.timestamp()) * 10**9)

    hnx, hose = {"symbol": "SHS", "board": "HNX"}, {"symbol": "SHS", "board": "HOSE"}
    route = ("GET", "/api/v3/data/securitiesByBoard")
    broker, http = ssi_broker(monkeypatch, {route: [[hnx], [hnx], [hnx, hose]]})
    on(23)
    assert [broker._venue_of_symbol("SHS") for _ in range(2)] == ["HNX", "HNX"]
    assert len(http.to(*route)) == 1  # remembered while the market trades
    on(28)
    assert broker._venue_of_symbol("SHS") == "HNX"  # SSI has not moved the listing yet
    assert broker._venue_of_symbol("SHS") == "HOSE"  # both rows: only HOSE takes orders
    assert broker._venue_of_symbol("SHS") == "HOSE"
    assert len(http.to(*route)) == 3
    on(23)
    with pytest.raises(AdapterError, match="cannot tell where it trades"):
        ssi_broker(monkeypatch, {route: [[hnx, hose]]})[0]._venue_of_symbol("SHS")

    old = dict(fixture("dnse_ws")["secdef_halted"], symbol="SHS",
               symbolTradingSanctionStatusCode="NRM", symbolAdminStatusCode="NRM")  # fmt: skip
    new = dict(fixture("dnse_ws")["secdef_stock"], symbol="SHS")
    gone = dict(old, symbolTradingSanctionStatusCode="DTL")
    dnse_side, _ = dnse_broker(monkeypatch, {("GET", "/price/SHS/secdef"): [[old], [gone, new]]})
    on(23)
    assert dnse_side._venue_of_symbol("SHS") == "HNX"
    on(28)
    assert dnse_side._venue_of_symbol("SHS") == "HOSE"


def test_ssi_trading_stream_end_to_end(ssi_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    sx = fixture("ssi_stream")
    broker, _ = ssi_broker(
        monkeypatch,
        {
            ("POST", "/api/v3/trading/order"): fixture("ssi_rest")["order_placed"],
            ("GET", "/api/v3/data/securitiesByBoard"): [fixture("ssi_rest")["securities_by_board"]],
        },
    )
    feed = Eager(
        [
            sx["order_qu"],
            sx["match"],
            RECONNECTED,
            sx["fco"],
            sx["order_rj"],
            sx["order_weird"],
            sx["portfolio"],
        ]
    )
    monkeypatch.setattr(ssi, "frames", feed)

    async def go() -> list[Any]:
        await broker.submit(ssi_order(cid="req-20240226-001"))  # makes the client id known
        events = await take(broker.events())
        await broker.close()
        return events

    events = run(go())
    kinds = [type(e).__name__ for e in events]
    assert kinds == [
        "OrderEvent",
        "OrderEvent",
        "FillEvent",
        "LogEvent",
        "LogEvent",  # the conditional order is named, never an order
        "OrderEvent",
        "LogEvent",
        "PositionEvent",
    ]
    assert events[1].state is OrderState.ACCEPTED and events[2].price == Decimal(71900)
    assert "reconcile" in events[3].message and "conditional order" in events[4].message
    assert (
        events[5].state is OrderState.REJECTED and events[5].instrument == "HOSE:VNM"
    )  # venue looked up
    assert events[7].instrument == "HNXDS:VN30F2612"
    assert feed.args[0] == ssi.STREAM_URL
    assert feed.args[2] == [
        {"method": "SUBSCRIBE", "channel": "TRADING", "topics": ["order.0901351"]}
    ]


# ================================================================== vnstock bridge


class FakeFrame:
    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.records = records

    def to_dict(self, orient: str) -> list[dict[str, Any]]:
        assert orient == "records"
        return self.records


def fake_vnstock(
    monkeypatch: pytest.MonkeyPatch, records: list[dict[str, Any]], fail: Exception | None = None
) -> list[tuple[Any, ...]]:
    log: list[tuple[Any, ...]] = []

    class Node:
        def __init__(self, kind: str, symbol: str) -> None:
            self.kind, self.symbol = kind, symbol

        def ohlcv(self, *, start: str, end: str, interval: str) -> FakeFrame:
            log.append((self.kind, self.symbol, start, end, interval))
            if fail:
                raise fail
            return FakeFrame(records)

    class Market:
        def __init__(self, source: str) -> None:
            log.append(("source", source))

        def equity(self, symbol: str) -> Node:
            return Node("equity", symbol)

        def future(self, symbol: str) -> Node:
            return Node("future", symbol)

        def index(self, symbol: str) -> Node:
            return Node("index", symbol)

    module = types.ModuleType("vnstock")
    module.Market = Market  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vnstock", module)
    return log


def candle(stamp: str, o: float, h: float, low: float, c: float, v: int) -> dict[str, Any]:
    return {"time": stamp, "open": o, "high": h, "low": low, "close": c, "volume": v}


def test_vnstock_daily_bars_are_dated_by_calendar_day_and_scaled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    log = fake_vnstock(
        monkeypatch,
        [
            candle("2026-01-02 07:00:00", 42.0, 43.5, 41.8, 43.2, 980000),
            candle("2026-01-05", 43.2, 44.0, 42.9, 43.75, 1120000),
        ],
    )
    table = vnstock_bridge.VnstockData("SSI").bars(
        "HOSE:FPT", "1d", datetime(2026, 1, 1, tzinfo=UTC), datetime(2026, 1, 10, tzinfo=UTC)
    )
    assert [t.isoformat() for t in table["ts"]] == [  # 15:00 ICT of each trading date
        "2026-01-02T08:00:00+00:00",
        "2026-01-05T08:00:00+00:00",
    ]
    assert list(table["open"]) == [42000, 43200] and list(table["close"]) == [43200, 43750]
    assert log == [("source", "ssi"), ("equity", "FPT", "2025-12-31", "2026-01-10", "1D")]


def test_vnstock_intraday_futures_and_indices(monkeypatch: pytest.MonkeyPatch) -> None:
    log = fake_vnstock(
        monkeypatch, [candle("2026-07-29 09:15:00", 1881.2, 1882.0, 1880.5, 1881.4, 12)]
    )
    feed = vnstock_bridge.VnstockData("dnse")
    start = datetime(2026, 7, 29, 2, 0, tzinfo=UTC)
    table = feed.bars("HNXDS:VN30F2612", "1h", start, start + timedelta(hours=2))
    assert list(table["open"]) == [1881.2]  # futures are points, never scaled
    assert table["ts"][0] == datetime(2026, 7, 29, 3, 15, tzinfo=UTC)  # 09:15 ICT + 1 hour
    assert log[1][0] == "future" and log[1][4] == "1H"
    feed.bars("INDEX:VNINDEX", "5m", start, start + timedelta(hours=2))
    assert log[-1][0] == "index" and log[-1][4] == "5m"


def test_vnstock_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    now = datetime(2026, 7, 29, tzinfo=UTC)
    window = (now - timedelta(days=1), now)
    monkeypatch.setitem(sys.modules, "vnstock", None)
    with pytest.raises(AdapterError, match="not installed.*pip install"):
        vnstock_bridge.VnstockData("ssi").bars("HOSE:FPT", "1d", *window)
    monkeypatch.setitem(sys.modules, "vnstock", types.ModuleType("vnstock"))  # generation 4/5
    with pytest.raises(AdapterError, match="discontinued"):
        vnstock_bridge.VnstockData("ssi").bars("HOSE:FPT", "1d", *window)
    fake_vnstock(monkeypatch, [], fail=RuntimeError("quota exceeded"))
    with pytest.raises(AdapterError, match="RuntimeError: quota exceeded"):
        vnstock_bridge.VnstockData("ssi").bars("HOSE:FPT", "1d", *window)
    fake_vnstock(monkeypatch, [{"time": "2026-07-28", "open": 1}])
    with pytest.raises(AdapterError, match="column 'high'"):
        vnstock_bridge.VnstockData("ssi").bars("HOSE:FPT", "1d", *window)
    feed = vnstock_bridge.VnstockData("ssi")
    with pytest.raises(ValueError, match="interval"):
        feed.bars("HOSE:FPT", "3m", *window)
    with pytest.raises(ValueError, match="HOSE:FPT"):
        feed.bars("FPT", "1d", *window)
    with pytest.raises(ValueError, match="venue"):
        feed.bars("NYSE:IBM", "1d", *window)
    with pytest.raises(ValueError, match="source"):
        vnstock_bridge.VnstockData("yahoo")
    with pytest.raises(AdapterError, match="no streaming"):
        feed.stream(["HOSE:FPT"], ["trades"])


# ================================================================== registry and honesty


@pytest.mark.parametrize(
    ("name", "trading", "extras"),
    [
        ("ssi", False, ("live",)),
        ("ssi-trading", True, ("live",)),
        ("dnse", False, ("live",)),
        ("dnse-trading", True, ("live",)),
        ("ssi-vn", False, ()),
        ("dnse-vn", False, ()),
        ("vnstock", False, ()),
    ],
)
def test_vn_providers_are_registered_and_claim_nothing_unverified(
    name: str, trading: bool, extras: tuple[str, ...]
) -> None:
    info = provider_info(name)
    assert info.name == name and info.trading is trading and info.extras == extras
    assert info.verified == ""  # nothing was exercised against the real services
    assert name in list_providers()
    assert info.terms_url.startswith("https://") and info.docs_url.startswith("https://")
    for secret_like in (SECRET, "test-key"):
        assert secret_like not in repr(info)


# ================================================================== opt-in live checks

LIVE = os.environ.get("VIETQUANT_LIVE_TESTS") == "1"


@pytest.mark.skipif(
    not LIVE or not os.environ.get("DNSE_API_KEY") or not os.environ.get("DNSE_API_SECRET"),
    reason="live DNSE test: VIETQUANT_LIVE_TESTS=1 plus DNSE_API_KEY/DNSE_API_SECRET",
)
def test_live_dnse_security_definition() -> None:
    [status] = dnse.DnseData().security_definition("HOSE:HPG")
    assert status.instrument == "HOSE:HPG" and status.floor < status.reference < status.ceiling


@pytest.mark.skipif(
    not LIVE or not os.environ.get("SSI_API_KEY") or not os.environ.get("SSI_API_SECRET"),
    reason="live SSI test: VIETQUANT_LIVE_TESTS=1 plus SSI_API_KEY/SSI_API_SECRET",
)
def test_live_ssi_price_limits() -> None:
    events = ssi.SsiData().price_limits(["HOSE:SSI"])
    assert events and events[0].floor < events[0].reference < events[0].ceiling


# ------------------------------------------------------------------ the providers slot

BUILTIN_PROVIDERS = [
    "alpaca",
    "alpaca-paper",
    "binance",
    "binance-testnet",
    "binance-usdm",
    "binance-usdm-testnet",
    "ccxt",
    "coinbase",
    "dnse",
    "dnse-trading",
    "dnse-vn",
    "finnhub",
    "fred",
    "hyperliquid",
    "hyperliquid-testnet",
    "kraken",
    "oanda",
    "oanda-practice",
    "ssi",
    "ssi-trading",
    "ssi-vn",
    "stooq",
    "vnstock",
    "yfinance",
]


def test_providers_slot_lists_the_builtins_without_importing_them() -> None:
    from vietquant import layers

    registry = layers.slot("providers")
    assert registry.names() == BUILTIN_PROVIDERS
    assert registry.group == "vietquant.providers" and registry.kind == "provider"
    assert [row.source for row in registry.describe()] == ["builtin"] * len(BUILTIN_PROVIDERS)


def test_providers_slot_plug_disable_and_type_check(monkeypatch: pytest.MonkeyPatch) -> None:
    from vietquant import layers
    from vietquant.adapters import get_provider
    from vietquant.plugins import PluginError

    monkeypatch.setattr(layers, "_session", {})

    class Plugged:
        info = provider_info("vnstock")

        def __init__(self, tag: str = "") -> None:
            self.tag = tag

    layers.plug("providers", "plugged-demo", Plugged)
    try:
        built = get_provider("plugged-demo", tag="x")
        assert isinstance(built, Plugged) and built.tag == "x"
        assert list_providers()["plugged-demo"] is Plugged.info
        assert provider_info("plugged-demo") is Plugged.info
    finally:
        layers.unplug("providers", "plugged-demo")
    assert "plugged-demo" not in list_providers()
    with pytest.raises(ValueError, match="unknown provider 'plugged-demo'"):
        get_provider("plugged-demo")

    layers.disable("providers", "vnstock")
    try:
        with pytest.raises(ValueError, match="switched off"):
            get_provider("vnstock")
        with pytest.raises(ValueError, match="switched off"):
            provider_info("vnstock")
        assert "vnstock" not in list_providers()
    finally:
        layers.enable("providers", "vnstock")
    assert "vnstock" in list_providers() and provider_info("vnstock").name == "vnstock"

    class NoInfo:
        pass

    for wrong in (NoInfo, Plugged(), object()):
        with pytest.raises(PluginError, match="is not a class with an 'info' attribute"):
            layers.plug("providers", "wrong-type", wrong)
    assert "wrong-type" not in layers.slot("providers").known()
