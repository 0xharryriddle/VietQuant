"""Offline tests for the global adapters: Stooq, Alpaca, Finnhub, OANDA, yfinance and FRED.

Wire payloads in ``tests/fixtures/adapters/global`` are hand-made copies of the formats shown in
each provider's documentation.  No network, no real keys: credentials are monkeypatched into
the environment.  Live checks run only with ``VIETQUANT_LIVE_TESTS=1``.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from vietquant.adapters import _global as g
from vietquant.adapters import alpaca, finnhub, fred, get_provider, oanda, provider_info, stooq
from vietquant.adapters import yfinance_bridge as yfb
from vietquant.adapters._http import TransportError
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
    BarEvent,
    FillEvent,
    InstrumentStatus,
    LogEvent,
    OrderEvent,
    OrderState,
    QuoteTick,
    StatusEvent,
    TradeTick,
)

FIXTURES = Path(__file__).parent / "fixtures" / "adapters" / "global"
LIVE = os.environ.get("VIETQUANT_LIVE_TESTS") == "1"
ALL_ENV = (
    "STOOQ_API_KEY",
    "ALPACA_API_KEY_ID",
    "ALPACA_API_SECRET_KEY",
    "FINNHUB_API_KEY",
    "OANDA_PRACTICE_TOKEN",
    "OANDA_PRACTICE_ACCOUNT_ID",
    "FRED_API_KEY",
)


def fixture(name: str) -> str:
    return (FIXTURES / name).read_text()


def jsonl(name: str) -> list[Any]:
    return [g.loads(line) for line in fixture(name).splitlines() if line.strip()]


def at(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ALL_ENV:
        monkeypatch.delenv(name, raising=False)


class FakeRequest:
    """Replacement for ``_http.request``: records calls and serves queued bodies/errors."""

    def __init__(self, *responses: bytes | Exception) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def __call__(self, method: str, url: str, **kwargs: Any) -> bytes:
        self.calls.append({"method": method, "url": url, **kwargs})
        item = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(item, Exception):
            raise item
        return item


def http_error(method: str, url: str, status: int, body: str) -> AdapterError:
    return AdapterError(f"{method} {url} failed with HTTP {status}: {body}")


async def collect(source: Any) -> list[Any]:
    return [item async for item in source]


# --------------------------------------------------------------------------- registry


def test_registry_lists_every_global_provider_with_honest_facts() -> None:
    names = (
        "stooq",
        "alpaca",
        "alpaca-paper",
        "finnhub",
        "oanda",
        "oanda-practice",
        "yfinance",
        "fred",
    )
    infos = {name: provider_info(name) for name in names}
    expected = {
        "stooq": ("STOOQ_API_KEY",),
        "alpaca": ("ALPACA_API_KEY_ID", "ALPACA_API_SECRET_KEY"),
        "alpaca-paper": ("ALPACA_API_KEY_ID", "ALPACA_API_SECRET_KEY"),
        "finnhub": ("FINNHUB_API_KEY",),
        "oanda": ("OANDA_PRACTICE_TOKEN", "OANDA_PRACTICE_ACCOUNT_ID"),
        "oanda-practice": ("OANDA_PRACTICE_TOKEN", "OANDA_PRACTICE_ACCOUNT_ID"),
        "yfinance": (),
        "fred": ("FRED_API_KEY",),
    }
    for name, env in expected.items():
        info = infos[name]
        assert info.name == name and info.env == env and info.terms_url.startswith("https://")
        assert info.requires_key == bool(env)
    # keyed services were never called with real keys: nothing may claim live verification
    for name in ("alpaca", "alpaca-paper", "finnhub", "oanda", "oanda-practice", "fred"):
        assert infos[name].verified == ""
    assert "browser check" in infos["stooq"].verified and "2026-11-20" in infos["stooq"].verified
    assert infos["yfinance"].verified and infos["yfinance"].extras == ("providers",)
    assert infos["alpaca-paper"].paper_trading and infos["alpaca-paper"].trading
    assert infos["oanda-practice"].paper_trading and not infos["oanda"].trading


# --------------------------------------------------------------------------- shared helpers


def test_rfc3339_ns_is_exact_and_rejects_garbage() -> None:
    base = int(at(2021, 2, 22, 15, 51, 44).timestamp()) * 10**9
    assert g.rfc3339_ns("2021-02-22T15:51:44.208123456Z") == base + 208123456
    assert g.rfc3339_ns("2021-02-22T15:51:44Z") == base
    assert g.rfc3339_ns("2021-02-22T10:51:44-05:00") == base  # offsets are applied
    for bad in ("2021-02-22", "2021-02-30T00:00:00Z", None, 5):
        with pytest.raises(AdapterError, match="time"):
            g.rfc3339_ns(bad)


def test_window_and_interval_validation_names_the_field() -> None:
    with pytest.raises(ValueError, match="start"):
        g.check_window(datetime(2026, 1, 1), at(2026, 1, 2))
    with pytest.raises(ValueError, match="after end"):
        g.check_window(at(2026, 1, 3), at(2026, 1, 2))
    with pytest.raises(ValueError, match="interval"):
        g.interval_seconds("7m")
    with pytest.raises(AdapterError, match="'p'"):
        g.dec(float("nan"), "p")


# --------------------------------------------------------------------------- Stooq


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("AAPL", "aapl.us"),
        ("aapl.us", "aapl.us"),
        ("VOD.UK", "vod.uk"),
        ("EURUSD", "eurusd"),
        ("^SPX", "^spx"),
        ("GC.F", "gc.f"),
        ("STOOQ:^DJI", "^dji"),
    ],
)
def test_stooq_symbol_conventions(raw: str, expected: str) -> None:
    assert stooq.stooq_symbol(raw) == expected


def test_stooq_symbol_rejects_ambiguous_input() -> None:
    for bad in ("", "BRK B", "TOOLONGTICKER"):
        with pytest.raises(ValueError):
            stooq.stooq_symbol(bad)
    assert stooq.stooq_symbol("sap", default_suffix="de") == "sap.de"


def test_stooq_bars_parse_csv_and_window(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeRequest(fixture("stooq_aapl_us.csv").encode())
    monkeypatch.setattr(stooq, "request", fake)
    table = stooq.StooqData().bars("AAPL", "1d", at(2026, 3, 3), at(2026, 3, 5))
    # a daily bar is stamped at the next 00:00 UTC, so bars closing in [Mar 3, Mar 5] are the
    # sessions of Mar 2, 3 and 4
    assert table["ts"] == (at(2026, 3, 3), at(2026, 3, 4), at(2026, 3, 5))
    assert table["close"] == (101.0, 100.75, 102.9)
    assert table["volume"][0] == 1200000.0 and set(table["symbol"]) == {"aapl.us"}
    params = fake.calls[0]["params"]
    assert params["s"] == "aapl.us" and params["i"] == "d" and params["apikey"] is None
    narrow = stooq.StooqData().bars("AAPL", "1d", at(2026, 3, 4), at(2026, 3, 4))
    assert narrow["ts"] == (at(2026, 3, 4),)


def test_stooq_fx_rows_without_volume_get_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stooq, "request", FakeRequest(fixture("stooq_eurusd.csv").encode()))
    table = stooq.StooqData().bars("eurusd", "1d", at(2026, 3, 1), at(2026, 3, 10))
    assert table["volume"] == (0.0, 0.0) and table["close"] == (1.088, 1.0895)


def test_stooq_sends_apikey_from_env_only_when_set(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeRequest(fixture("stooq_aapl_us.csv").encode())
    monkeypatch.setattr(stooq, "request", fake)
    monkeypatch.setenv("STOOQ_API_KEY", "k-test")
    stooq.StooqData().bars("aapl.us", "1d", at(2026, 3, 1), at(2026, 3, 10))
    assert fake.calls[0]["params"]["apikey"] == "k-test"


def test_stooq_browser_check_and_no_data_are_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stooq, "request", FakeRequest(fixture("stooq_browser_check.html").encode()))
    with pytest.raises(AdapterError, match=r"browser check.*STOOQ_API_KEY"):
        stooq.StooqData().bars("aapl.us", "1d", at(2026, 3, 1), at(2026, 3, 10))
    monkeypatch.setattr(stooq, "request", FakeRequest(b"No data"))
    with pytest.raises(AdapterError, match="no data for 'zzzz.us'"):
        stooq.StooqData().bars("zzzz.us", "1d", at(2026, 3, 1), at(2026, 3, 10))
    monkeypatch.setattr(stooq, "request", FakeRequest(b"Date,Open\n2026-03-02,1\n"))
    with pytest.raises(AdapterError, match="lacks columns"):
        stooq.StooqData().bars("aapl.us", "1d", at(2026, 3, 1), at(2026, 3, 10))


def test_stooq_rejects_intraday_and_streaming() -> None:
    with pytest.raises(ValueError, match="'1d' only"):
        stooq.StooqData().bars("aapl.us", "5m", at(2026, 3, 1), at(2026, 3, 2))
    with pytest.raises(AdapterError, match="no streaming"):
        stooq.StooqData().stream(["aapl.us"], ["trades"])


# --------------------------------------------------------------------------- Alpaca data


def test_alpaca_missing_credentials_name_the_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeRequest(b"{}")
    monkeypatch.setattr(alpaca, "request", fake)
    with pytest.raises(MissingCredentials, match="ALPACA_API_KEY_ID"):
        alpaca.AlpacaData().bars("AAPL", "1m", at(2026, 3, 2), at(2026, 3, 3))
    monkeypatch.setenv("ALPACA_API_KEY_ID", "id-test")
    with pytest.raises(MissingCredentials, match="ALPACA_API_SECRET_KEY"):
        alpaca.AlpacaData().bars("AAPL", "1m", at(2026, 3, 2), at(2026, 3, 3))
    assert not fake.calls  # nothing was sent unauthenticated


def test_alpaca_bars_paginate_stamp_close_and_filter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALPACA_API_KEY_ID", "id-test")
    monkeypatch.setenv("ALPACA_API_SECRET_KEY", "secret-test")
    fake = FakeRequest(
        fixture("alpaca_bars_page1.json").encode(), fixture("alpaca_bars_page2.json").encode()
    )
    monkeypatch.setattr(alpaca, "request", fake)
    table = alpaca.AlpacaData().bars(
        "ALPACA:AAPL", "1m", at(2026, 3, 2, 14, 31), at(2026, 3, 2, 14, 33)
    )
    # Alpaca stamps bar start; close = start + 1m, kept when inside [14:31, 14:33]
    assert table["ts"] == tuple(at(2026, 3, 2, 14, m) for m in (31, 32, 33))
    assert table["close"] == (100.4, 100.8, 100.9) and table["volume"] == (1200.0, 800.0, 500.0)
    first, second = fake.calls
    assert first["headers"] == {"APCA-API-KEY-ID": "id-test", "APCA-API-SECRET-KEY": "secret-test"}
    assert first["params"]["feed"] == "iex" and first["params"]["timeframe"] == "1Min"
    assert first["params"]["start"].startswith("2026-03-02T14:30:00")  # start - one bar
    assert first["params"]["adjustment"] == "raw" and "page_token" not in first["params"]
    assert second["params"]["page_token"] == "TOKEN2"


def test_alpaca_daily_bars_close_on_their_new_york_date() -> None:
    page = {  # two Fridays opening at New York midnight: EST in January, EDT in July
        "bars": {
            "AAPL": [
                {"t": "2026-01-16T05:00:00Z", "o": 1, "h": 2, "l": 1, "c": 2, "v": 10},
                {"t": "2026-07-17T04:00:00Z", "o": 2, "h": 3, "l": 2, "c": 3, "v": 20},
            ]
        }
    }
    rows = alpaca.parse_bars_page(page, "AAPL", 86400)
    # 16:00 New York: 21:00 UTC in January, 20:00 UTC in July; start + 24 h would be Saturday
    assert [r[0] for r in rows] == [at(2026, 1, 16, 21), at(2026, 7, 17, 20)]
    minute = alpaca.parse_bars_page(page, "AAPL", 60)
    assert minute[0][0] == at(2026, 1, 16, 5, 1)


def test_alpaca_data_events_map_documented_stream_messages() -> None:
    messages = g.loads(fixture("alpaca_data_stream.json"))
    events = alpaca.data_events(messages, ts_init=7)
    kinds = [type(e) for e in events]
    assert kinds == [TradeTick, QuoteTick, BarEvent, LogEvent]
    trade, quote, bar, correction = events
    assert trade.instrument == "ALPACA:AAPL" and trade.price == Decimal("126.55")
    assert trade.size == Decimal(100) and trade.trade_id == "96921" and trade.ts_init == 7
    expected = int(at(2021, 2, 22, 15, 51, 44).timestamp()) * 10**9 + 208123456
    assert trade.ts_event == expected
    assert (quote.bid, quote.ask, quote.ask_size) == (Decimal("87.66"), Decimal("87.68"), 4)
    # the stream stamps the bar start (19:15); the event is the bar close
    assert bar.interval == "1m" and bar.close == Decimal("389.12")
    assert bar.ts_event == int(at(2021, 2, 22, 19, 16).timestamp()) * 10**9
    assert correction.level == "warning" and "ALPACA:EEM" in correction.message


def test_alpaca_stream_error_message_raises() -> None:
    with pytest.raises(AdapterError, match="406.*connection limit exceeded"):
        alpaca.data_events([{"T": "error", "code": 406, "msg": "connection limit exceeded"}], 0)


def test_alpaca_stream_authenticates_subscribes_and_flags_reconnects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ALPACA_API_KEY_ID", "id-test")
    monkeypatch.setenv("ALPACA_API_SECRET_KEY", "secret-test")
    seen: dict[str, Any] = {}

    class Ws:
        def __init__(self) -> None:
            self.sent: list[Any] = []
            self.replies = [
                b'[{"T":"success","msg":"connected"}]',
                b'[{"T":"success","msg":"authenticated"}]',
            ]

        async def recv(self) -> bytes:
            return self.replies.pop(0)

        async def send(self, text: str) -> None:
            self.sent.append(json.loads(text))

    async def fake_stream(url: str, subscribe: Any, *, decode: Any, on_connect: Any, **kw: Any):
        ws = Ws()
        await on_connect(ws)
        seen.update(url=url, subscribe=subscribe, sent=ws.sent)
        yield decode(fixture("alpaca_data_stream.json"))
        yield RECONNECTED

    monkeypatch.setattr(alpaca, "stream_messages", fake_stream)
    events = asyncio.run(
        collect(alpaca.AlpacaData().stream(["AAPL", "ALPACA:AMD"], ["trades", "quotes"]))
    )
    assert seen["url"] == "wss://stream.data.alpaca.markets/v2/iex"
    assert seen["sent"] == [{"action": "auth", "key": "id-test", "secret": "secret-test"}]
    assert seen["subscribe"] == [
        {"action": "subscribe", "trades": ["AAPL", "AMD"], "quotes": ["AAPL", "AMD"]}
    ]
    assert [type(e) for e in events] == [TradeTick, QuoteTick, BarEvent, LogEvent, LogEvent]
    assert "reconnected" in events[-1].message


def test_alpaca_stream_rejects_unsupported_channels_and_bad_auth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ALPACA_API_KEY_ID", "id-test")
    monkeypatch.setenv("ALPACA_API_SECRET_KEY", "secret-test")
    with pytest.raises(AdapterError, match="unsupported: \\['book'\\]"):
        asyncio.run(collect(alpaca.AlpacaData().stream(["AAPL"], ["book"])))

    class Ws:
        replies = [
            b'[{"T":"success","msg":"connected"}]',
            b'[{"T":"error","code":402,"msg":"auth failed"}]',
        ]

        async def recv(self) -> bytes:
            return self.replies.pop(0)

        async def send(self, text: str) -> None:
            return None

    async def fake_stream(url: str, subscribe: Any, *, on_connect: Any, **kw: Any):
        await on_connect(Ws())
        yield {}

    monkeypatch.setattr(alpaca, "stream_messages", fake_stream)
    with pytest.raises(AdapterError, match="402.*auth failed") as excinfo:
        asyncio.run(collect(alpaca.AlpacaData().stream(["AAPL"], ["trades"])))
    assert "secret-test" not in str(excinfo.value)


# --------------------------------------------------------------------------- Alpaca broker


def order(**overrides: Any) -> OrderRequest:
    fields: dict[str, Any] = {
        "client_order_id": "c-1",
        "instrument": "ALPACA:AAPL",
        "side": Side.BUY,
        "quantity": Decimal("10"),
    }
    return OrderRequest(**{**fields, **overrides})


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({}, {"type": "market", "time_in_force": "day"}),
        (
            {"order_type": "limit", "price": Decimal("100.50"), "time_in_force": "gtc"},
            {"type": "limit", "time_in_force": "gtc", "limit_price": "100.50"},
        ),
        ({"order_type": "MOO"}, {"type": "market", "time_in_force": "opg"}),
        ({"order_type": "MOC"}, {"type": "market", "time_in_force": "cls"}),
        (
            {"order_type": "LOO", "price": Decimal("99")},
            {"type": "limit", "time_in_force": "opg", "limit_price": "99"},
        ),
        (
            {"order_type": "LOC", "price": Decimal("99")},
            {"type": "limit", "time_in_force": "cls", "limit_price": "99"},
        ),
        ({"time_in_force": "ioc", "side": Side.SELL}, {"time_in_force": "ioc", "side": "sell"}),
        ({"quantity": Decimal("0.5")}, {"qty": "0.5"}),
    ],
)
def test_alpaca_order_mapping(overrides: dict[str, Any], expected: dict[str, str]) -> None:
    body = alpaca.build_order(order(**overrides))
    assert body["symbol"] == "AAPL" and body["client_order_id"] == "c-1"
    assert {k: body[k] for k in expected} == expected


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"order_type": "limit"}, "positive price"),
        ({"price": Decimal("1")}, "no price"),
        ({"quantity": Decimal("0")}, "quantity"),
        ({"order_type": "MOO", "time_in_force": "gtc"}, "'day'"),
        ({"order_type": "stop"}, "order_type"),
        ({"time_in_force": "forever"}, "time_in_force"),
        ({"client_order_id": ""}, "client_order_id"),
        ({"instrument": "AAPL"}, "VENUE:SYMBOL"),
    ],
)
def test_alpaca_order_rejects_invalid_requests(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        alpaca.build_order(order(**overrides))


def test_alpaca_broker_refuses_live_hosts() -> None:
    with pytest.raises(ValueError, match="paper-api.alpaca.markets"):
        alpaca.AlpacaPaperBroker(base_url="https://api.alpaca.markets")


def test_alpaca_trade_updates_lifecycle() -> None:
    events: list[Any] = []
    for message in g.loads(fixture("alpaca_trade_updates.json")):
        events += alpaca.trade_update_events(message, ts_init=9)
    kinds = [(type(e).__name__, getattr(e, "state", None)) for e in events]
    assert kinds == [
        ("OrderEvent", OrderState.ACCEPTED),
        ("FillEvent", None),
        ("OrderEvent", OrderState.PARTIALLY_FILLED),
        ("FillEvent", None),
        ("OrderEvent", OrderState.FILLED),
        ("OrderEvent", OrderState.CANCELED),
    ]  # pending_new and control messages produce nothing
    accepted, fill1, partial, fill2, filled, canceled = events
    assert accepted.price == Decimal("100.50") and accepted.order_type == "limit"
    assert (fill1.price, fill1.quantity, fill1.trade_id) == (Decimal("100.40"), 4, "x-1")
    assert fill1.instrument == "ALPACA:AAPL" and fill1.side is Side.BUY
    assert partial.filled == 4 and partial.quantity == 10 and partial.venue_order_id == "o-1"
    assert fill2.quantity == 6 and filled.filled == 10 and filled.state.is_terminal
    assert canceled.order_type == "MOO" and canceled.side is Side.SELL  # market + tif opg
    assert accepted.ts_event == g.rfc3339_ns("2026-03-02T14:30:00.100Z")


def test_alpaca_unauthorized_trade_stream_raises() -> None:
    bad = {"stream": "authorization", "data": {"status": "unauthorized", "action": "authenticate"}}
    with pytest.raises(AdapterError, match="refused the credentials"):
        alpaca.trade_update_events(bad, 0)


def broker_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALPACA_API_KEY_ID", "id-test")
    monkeypatch.setenv("ALPACA_API_SECRET_KEY", "secret-test")


def test_alpaca_submit_sends_order_and_cancel_uses_venue_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker_env(monkeypatch)
    fake = FakeRequest(b'{"id": "o-1", "status": "accepted"}', b"")
    monkeypatch.setattr(alpaca, "request", fake)
    broker = alpaca.AlpacaPaperBroker()

    async def flow() -> None:
        await broker.submit(order(order_type="limit", price=Decimal("100")))
        await broker.cancel("c-1")

    asyncio.run(flow())
    post, delete = fake.calls
    assert (post["method"], post["url"]) == ("POST", "https://paper-api.alpaca.markets/v2/orders")
    assert post["body"]["limit_price"] == "100" and post["headers"]["APCA-API-KEY-ID"] == "id-test"
    assert (delete["method"], delete["url"]) == (
        "DELETE",
        "https://paper-api.alpaca.markets/v2/orders/o-1",
    )


def test_alpaca_cancel_unknown_order_looks_up_client_id(monkeypatch: pytest.MonkeyPatch) -> None:
    broker_env(monkeypatch)
    fake = FakeRequest(b'{"id": "o-9"}', b"")
    monkeypatch.setattr(alpaca, "request", fake)
    asyncio.run(alpaca.AlpacaPaperBroker().cancel("c 9"))
    assert "orders:by_client_order_id?client_order_id=c%209" in fake.calls[0]["url"]
    assert fake.calls[1]["url"].endswith("/v2/orders/o-9")


def test_alpaca_http_refusal_becomes_rejected_event_other_errors_raise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker_env(monkeypatch)
    url = "https://paper-api.alpaca.markets/v2/orders"
    body = '{"code":40310000,"message":"insufficient buying power"}'
    monkeypatch.setattr(alpaca, "request", FakeRequest(http_error("POST", url, 403, body)))
    broker = alpaca.AlpacaPaperBroker()

    async def refused() -> OrderEvent:
        await broker.submit(order())
        return await anext(broker._pump.iterate())

    rejected = asyncio.run(refused())
    assert rejected.state is OrderState.REJECTED and rejected.reason == "insufficient buying power"
    assert rejected.client_order_id == "c-1" and rejected.instrument == "ALPACA:AAPL"

    monkeypatch.setattr(alpaca, "request", FakeRequest(http_error("POST", url, 401, "{}")))
    with pytest.raises(AdapterError, match="HTTP 401"):
        asyncio.run(alpaca.AlpacaPaperBroker().submit(order()))
    for lost in (TransportError("POST x failed: timed out"), b"{", b"{}"):
        monkeypatch.setattr(alpaca, "request", FakeRequest(lost))
        with pytest.raises(UnknownOutcome):
            asyncio.run(alpaca.AlpacaPaperBroker().submit(order()))


def test_alpaca_account_and_positions(monkeypatch: pytest.MonkeyPatch) -> None:
    broker_env(monkeypatch)
    account = (
        b'{"status":"ACTIVE","currency":"USD","cash":"90000.5","equity":"100250.25",'
        b'"buying_power":"200500.5","initial_margin":"1200"}'
    )
    positions = (
        b'[{"symbol":"AAPL","qty":"10","qty_available":"6","avg_entry_price":"100.4"},'
        b'{"symbol":"TSLA","qty":"-3","qty_available":"-3","avg_entry_price":"250"}]'
    )
    monkeypatch.setattr(alpaca, "request", FakeRequest(account, account, positions))
    broker = alpaca.AlpacaPaperBroker()

    async def flow() -> tuple[Any, Any]:
        await broker.connect()
        return await broker.account(), await broker.positions()

    acct, pos = asyncio.run(flow())
    assert (acct.cash, acct.equity, acct.buying_power, acct.margin_used) == (
        Decimal("90000.5"),
        Decimal("100250.25"),
        Decimal("200500.5"),
        Decimal(1200),
    )
    assert [(p.instrument, p.quantity, p.settled) for p in pos] == [
        ("ALPACA:AAPL", 10, 6),
        ("ALPACA:TSLA", -3, -3),
    ]
    assert pos[0].average_price == Decimal("100.4")


def test_alpaca_broker_events_flow_through_the_pump(monkeypatch: pytest.MonkeyPatch) -> None:
    broker_env(monkeypatch)
    sent: list[Any] = []

    class Ws:
        async def send(self, text: str) -> None:
            sent.append(json.loads(text))

        async def recv(self) -> bytes:  # the trade stream uses binary frames
            return (
                b'{"stream":"authorization","data":{"status":"authorized","action":"authenticate"}}'
            )

    async def fake_stream(url: str, subscribe: Any, *, decode: Any, on_connect: Any, **kw: Any):
        await on_connect(Ws())
        sent.append(subscribe)
        for message in json.loads(fixture("alpaca_trade_updates.json")):
            yield decode(json.dumps(message).encode())
        yield RECONNECTED

    monkeypatch.setattr(alpaca, "stream_messages", fake_stream)
    events = asyncio.run(collect(alpaca.AlpacaPaperBroker().events()))
    assert sent[0]["action"] == "auth"
    assert sent[1] == [{"action": "listen", "data": {"streams": ["trade_updates"]}}]
    assert len(events) == 7 and isinstance(events[-1], LogEvent)
    assert sum(isinstance(e, FillEvent) for e in events) == 2


# --------------------------------------------------------------------------- Finnhub


def test_finnhub_missing_key_names_variable() -> None:
    with pytest.raises(MissingCredentials, match="FINNHUB_API_KEY"):
        finnhub.FinnhubData().bars("AAPL", "1m", at(2026, 3, 2), at(2026, 3, 3))
    with pytest.raises(MissingCredentials, match="FINNHUB_API_KEY"):
        asyncio.run(collect(finnhub.FinnhubData().stream(["AAPL"], ["trades"])))


def test_finnhub_candles_use_header_token_and_stamp_close(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FINNHUB_API_KEY", "fh-test")
    fake = FakeRequest(fixture("finnhub_candles.json").encode())
    monkeypatch.setattr(finnhub, "request", fake)
    table = finnhub.FinnhubData().bars("AAPL", "1m", at(2026, 3, 2, 14, 31), at(2026, 3, 2, 14, 32))
    assert table["ts"] == (at(2026, 3, 2, 14, 31), at(2026, 3, 2, 14, 32))  # start + 1m
    assert table["close"] == (100.4, 100.8)
    call = fake.calls[0]
    assert call["url"].endswith("/stock/candle") and "fh-test" not in call["url"]
    assert call["headers"] == {"X-Finnhub-Token": "fh-test"}
    assert call["params"]["resolution"] == "1" and call["params"]["from"] == 1772461800


def test_finnhub_free_key_gets_a_clear_premium_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FINNHUB_API_KEY", "fh-test")
    err = http_error("GET", "https://finnhub.io/api/v1/stock/candle", 403, '{"error":"no access"}')
    monkeypatch.setattr(finnhub, "request", FakeRequest(err))
    with pytest.raises(AdapterError, match="Premium"):
        finnhub.FinnhubData().bars("AAPL", "1d", at(2026, 3, 2), at(2026, 3, 9))
    assert finnhub.parse_candles({"s": "no_data"}, 60) == []
    with pytest.raises(AdapterError, match="differ in length"):
        finnhub.parse_candles(
            {"s": "ok", "t": [1], "o": [1, 2], "h": [1], "l": [1], "c": [1], "v": [1]}, 60
        )


def test_finnhub_trade_events_and_errors() -> None:
    events: list[Any] = []
    messages = g.loads(fixture("finnhub_trades.json"))
    for message in messages[:2]:
        events += finnhub.trade_events(message, 5)
    assert [(e.instrument, e.price, e.size) for e in events] == [
        ("FINNHUB:BINANCE:BTCUSDT", Decimal("7296.89"), Decimal("0.011467")),
        ("FINNHUB:AAPL", Decimal("189.5"), Decimal(25)),
    ]
    assert events[0].ts_event == 1575526691134 * 1_000_000 and events[0].ts_init == 5
    with pytest.raises(AdapterError, match="too many symbols"):
        finnhub.trade_events(messages[2], 5)


def test_finnhub_stream_subscribes_per_symbol_and_redacts_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FINNHUB_API_KEY", "fh-secret")
    seen: dict[str, Any] = {}

    async def fake_stream(url: str, subscribe: Any, *, decode: Any, **kw: Any):
        seen.update(url=url, subscribe=subscribe)
        for message in json.loads(fixture("finnhub_trades.json"))[:2]:
            yield decode(json.dumps(message))
        raise AdapterError(f"websocket {url} failed after 3 retries: boom")

    monkeypatch.setattr(finnhub, "stream_messages", fake_stream)
    got: list[Any] = []

    async def run() -> None:
        async for event in finnhub.FinnhubData().stream(["AAPL", "BINANCE:BTCUSDT"], ["trades"]):
            got.append(event)

    with pytest.raises(AdapterError, match="boom") as excinfo:
        asyncio.run(run())
    assert "fh-secret" not in str(excinfo.value) and "token=***" in str(excinfo.value)
    assert seen["url"] == "wss://ws.finnhub.io?token=fh-secret"  # the token is a URL parameter
    assert seen["subscribe"] == [
        {"type": "subscribe", "symbol": "AAPL"},
        {"type": "subscribe", "symbol": "BINANCE:BTCUSDT"},
    ]
    assert [type(e) for e in got] == [TradeTick, TradeTick]


def test_finnhub_stream_only_supports_trades(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FINNHUB_API_KEY", "fh-test")
    with pytest.raises(AdapterError, match="only the 'trades' channel"):
        asyncio.run(collect(finnhub.FinnhubData().stream(["AAPL"], ["quotes"])))


# --------------------------------------------------------------------------- OANDA data


def oanda_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OANDA_PRACTICE_TOKEN", "tok-test")
    monkeypatch.setenv("OANDA_PRACTICE_ACCOUNT_ID", "101-001-0000000-001")


def test_oanda_missing_credentials_name_variables() -> None:
    with pytest.raises(MissingCredentials, match="OANDA_PRACTICE_TOKEN"):
        oanda.OandaData().bars("EUR_USD", "5m", at(2026, 3, 2), at(2026, 3, 3))
    with pytest.raises(MissingCredentials, match="OANDA_PRACTICE_ACCOUNT_ID"):
        asyncio.run(collect(oanda.OandaData().stream(["EUR_USD"], ["quotes"])))


def test_oanda_candles_drop_incomplete_and_stamp_close(monkeypatch: pytest.MonkeyPatch) -> None:
    oanda_env(monkeypatch)
    fake = FakeRequest(fixture("oanda_candles.json").encode())
    monkeypatch.setattr(oanda, "request", fake)
    table = oanda.OandaData().bars(
        "OANDA:EUR/USD", "5m", at(2026, 3, 2, 10, 5), at(2026, 3, 2, 10, 15)
    )
    assert table["ts"] == (
        at(2026, 3, 2, 10, 5),
        at(2026, 3, 2, 10, 10),
    )  # forming 10:10 candle dropped
    assert table["close"] == (1.0855, 1.0865) and table["volume"] == (120.0, 95.0)
    call = fake.calls[0]
    assert call["url"] == "https://api-fxpractice.oanda.com/v3/instruments/EUR_USD/candles"
    assert call["headers"] == {"Authorization": "Bearer tok-test"}
    assert call["params"]["granularity"] == "M5" and call["params"]["price"] == "M"
    assert call["params"]["from"].startswith("2026-03-02T10:00:00")


def test_oanda_long_ranges_are_windowed_below_the_candle_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    oanda_env(monkeypatch)
    fake = FakeRequest(b'{"candles": []}')
    monkeypatch.setattr(oanda, "request", fake)
    start = at(2026, 1, 1)
    table = oanda.OandaData().bars("EUR_USD", "1m", start, start + timedelta(days=7))
    assert len(table) == 0
    spans = [
        g.rfc3339_ns(c["params"]["to"][:-1] + "Z") - g.rfc3339_ns(c["params"]["from"][:-1] + "Z")
        for c in fake.calls
    ]
    assert len(fake.calls) == 3 and max(spans) <= 4000 * 60 * 10**9
    assert fake.calls[1]["params"]["from"] == fake.calls[0]["params"]["to"]  # contiguous windows


def test_oanda_rejects_bad_instrument_and_price() -> None:
    with pytest.raises(ValueError, match="EUR_USD"):
        oanda.OandaData().bars("EURUSD", "5m", at(2026, 3, 2), at(2026, 3, 3))
    with pytest.raises(ValueError, match="price"):
        oanda.OandaData(price="X")


def test_oanda_says_the_status_again_on_the_first_price_of_a_new_day() -> None:
    state: dict[str, Any] = {}

    def price(when: str) -> list[str]:
        line = {"type": "PRICE", "instrument": "EUR_USD", "time": when, "tradeable": False}
        events = oanda.pricing_events(line, 3, state)
        return [e.status.value for e in events if isinstance(e, StatusEvent)]

    assert price("2026-03-20T20:59:00.000000000Z") == ["halted"]  # Friday 16:59 in New York
    assert price("2026-03-21T02:00:00.000000000Z") == []  # 22:00 Friday: the same day there
    assert price("2026-03-22T21:06:00.000000000Z") == ["halted"]  # Sunday, still not tradeable
    assert price("2026-03-22T21:07:00.000000000Z") == []


def test_oanda_pricing_events_quote_and_tradeability() -> None:
    state: dict[str, Any] = {}
    events: list[Any] = []
    for line in jsonl("oanda_pricing_stream.jsonl"):
        events += oanda.pricing_events(line, 3, state)
    assert [type(e).__name__ for e in events] == [
        "StatusEvent",
        "QuoteTick",
        "QuoteTick",
        "StatusEvent",
        "QuoteTick",
    ]  # heartbeat ignored; status only when tradeability flips
    status_open, q1, q2, status_closed, q3 = events
    assert status_open.status is InstrumentStatus.TRADING
    assert (
        status_closed.status is InstrumentStatus.HALTED and "non-tradeable" in status_closed.detail
    )
    assert (q1.instrument, q1.bid, q1.ask, q1.bid_size) == (
        "OANDA:EUR_USD",
        Decimal("1.08500"),
        Decimal("1.08512"),
        Decimal(10000000),
    )
    assert q1.ts_event == g.rfc3339_ns("2026-03-02T10:00:00.540813660Z")
    assert q2.bid == Decimal("1.08490")
    assert q3.bid is None and q3.ask is None and q3.ask_size == 0


def test_oanda_stream_filters_channels_and_flags_reconnect(monkeypatch: pytest.MonkeyPatch) -> None:
    oanda_env(monkeypatch)
    seen: dict[str, Any] = {}

    async def fake_lines(url: str, headers: dict[str, str], **kw: Any):
        seen.update(url=url, headers=headers)
        for line in jsonl("oanda_pricing_stream.jsonl"):
            yield line
        yield RECONNECTED

    monkeypatch.setattr(oanda, "reconnecting_lines", fake_lines)
    events = asyncio.run(collect(oanda.OandaData().stream(["EUR_USD", "GBP/USD"], ["quotes"])))
    assert [type(e) for e in events] == [QuoteTick, QuoteTick, QuoteTick, LogEvent]
    assert seen["url"] == (
        "https://stream-fxpractice.oanda.com/v3/accounts/101-001-0000000-001/pricing/stream"
        "?instruments=EUR_USD%2CGBP_USD"
    )
    assert seen["headers"] == {"Authorization": "Bearer tok-test"}
    with pytest.raises(AdapterError, match="'quotes' and 'status'"):
        asyncio.run(collect(oanda.OandaData().stream(["EUR_USD"], ["trades"])))


# --------------------------------------------------------------------------- OANDA chunked HTTP


class _StreamHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    release = threading.Event()

    def log_message(self, *args: Any) -> None:
        return None

    def _chunk(self, data: bytes) -> None:
        self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
        self.wfile.flush()

    def do_GET(self) -> None:
        if self.path.startswith("/denied"):
            body = b'{"errorMessage":"Insufficient authorization"}'
            self.send_response(401)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        self._chunk(b'{"type":"HEARTBEAT","time":"2026-03-02T10:00:00.000000000Z"}\n{"type":"PR')
        self._chunk(b'ICE"}\n')  # a JSON line split across chunks must be reassembled
        if self.path.startswith("/hold"):
            self.release.wait(10)
            return
        self.wfile.write(b"0\r\n\r\n")


@pytest.fixture
def stream_server():
    _StreamHandler.release = threading.Event()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _StreamHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    _StreamHandler.release.set()
    server.shutdown()
    server.server_close()


def test_stream_lines_reassembles_chunked_json_lines(stream_server: str) -> None:
    lines = asyncio.run(collect(oanda.stream_lines(f"{stream_server}/ok", {"Authorization": "x"})))
    assert [json.loads(line)["type"] for line in lines] == ["HEARTBEAT", "PRICE"]


def test_stream_lines_http_error_is_adapter_error_without_headers(stream_server: str) -> None:
    with pytest.raises(AdapterError, match="HTTP 401.*Insufficient authorization") as excinfo:
        asyncio.run(
            collect(oanda.stream_lines(f"{stream_server}/denied", {"Authorization": "Bearer s3"}))
        )
    assert "s3" not in str(excinfo.value)


def test_stream_lines_closes_cleanly_while_server_is_still_streaming(stream_server: str) -> None:
    async def first_line_then_close() -> bytes:
        lines = oanda.stream_lines(f"{stream_server}/hold", {})
        first = await anext(lines)
        await lines.aclose()
        return first

    assert asyncio.run(asyncio.wait_for(first_line_then_close(), 5)).startswith(
        b'{"type":"HEARTBEAT"'
    )


def test_reconnecting_lines_retries_server_errors_and_flags_the_gap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = {"n": 0}

    async def flaky(url: str, headers: dict[str, str], **kw: Any):
        attempts["n"] += 1
        if attempts["n"] == 1:
            yield b'{"type":"HEARTBEAT"}\n'
            raise AdapterError("GET https://x/y failed with HTTP 503: down")
        if attempts["n"] == 2:
            yield b'{"type":"PRICE","n":2}\n'
            return
        yield b'{"type":"PRICE","n":3}\n'

    async def no_sleep(_: float) -> None:
        return None

    monkeypatch.setattr(oanda, "stream_lines", flaky)
    monkeypatch.setattr(oanda.asyncio, "sleep", no_sleep)

    async def run() -> list[Any]:
        out = []
        async for item in oanda.reconnecting_lines("https://x/y", {}):
            out.append(item)
            if len(out) == 5:
                break
        return out

    out = asyncio.run(run())
    assert [i if i is RECONNECTED else i["type"] for i in out] == [
        "HEARTBEAT",
        RECONNECTED,
        "PRICE",
        RECONNECTED,
        "PRICE",
    ]


def test_reconnecting_lines_does_not_retry_auth_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"n": 0}

    async def denied(url: str, headers: dict[str, str], **kw: Any):
        calls["n"] += 1
        raise AdapterError("GET https://x/y failed with HTTP 401: bad token")
        yield b""

    monkeypatch.setattr(oanda, "stream_lines", denied)
    with pytest.raises(AdapterError, match="HTTP 401"):
        asyncio.run(collect(oanda.reconnecting_lines("https://x/y", {})))
    assert calls["n"] == 1


# --------------------------------------------------------------------------- OANDA broker


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({}, {"type": "MARKET", "units": "10", "timeInForce": "FOK"}),
        ({"side": Side.SELL}, {"type": "MARKET", "units": "-10", "timeInForce": "FOK"}),
        ({"time_in_force": "ioc"}, {"type": "MARKET", "timeInForce": "IOC"}),
        (
            {"order_type": "limit", "price": Decimal("1.0850"), "time_in_force": "gtc"},
            {"type": "LIMIT", "price": "1.0850", "timeInForce": "GTC"},
        ),
        ({"order_type": "limit", "price": Decimal("1.0850")}, {"timeInForce": "GFD"}),
    ],
)
def test_oanda_order_mapping(overrides: dict[str, Any], expected: dict[str, str]) -> None:
    body = oanda.build_order(order(instrument="OANDA:EUR_USD", **overrides))["order"]
    assert body["instrument"] == "EUR_USD" and body["clientExtensions"] == {"id": "c-1"}
    assert body["positionFill"] == "DEFAULT"
    assert {k: body[k] for k in expected} == expected


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"order_type": "MOO"}, "'market' or 'limit'"),
        ({"order_type": "limit"}, "positive price"),
        ({"price": Decimal("1")}, "no price"),
        ({"time_in_force": "forever"}, "time_in_force"),
        ({"quantity": Decimal("-1")}, "quantity"),
        ({"client_order_id": "x" * 129}, "client_order_id"),
        ({"instrument": "OANDA:EURUSD"}, "EUR_USD"),
    ],
)
def test_oanda_order_rejects_invalid_requests(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        oanda.build_order(order(**{"instrument": "OANDA:EUR_USD", **overrides}))


def test_oanda_broker_refuses_non_practice_hosts() -> None:
    with pytest.raises(ValueError, match="fxpractice"):
        oanda.OandaPracticeBroker(rest_url="https://api-fxtrade.oanda.com")


def test_oanda_transactions_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    broker = oanda.OandaPracticeBroker()
    out = [broker.transaction_events(tx, 4) for tx in jsonl("oanda_transactions.jsonl")]
    assert out[0] == []  # heartbeat
    accepted = out[1][0]
    assert (accepted.state, accepted.side, accepted.quantity, accepted.price) == (
        OrderState.ACCEPTED,
        Side.BUY,
        1000,
        Decimal("1.08400"),
    )
    assert accepted.order_type == "limit" and accepted.instrument == "OANDA:EUR_USD"
    fill1, partial = out[2]
    assert isinstance(fill1, FillEvent) and (fill1.quantity, fill1.price) == (
        400,
        Decimal("1.08390"),
    )
    assert partial.state is OrderState.PARTIALLY_FILLED and partial.filled == 400
    fill2, filled = out[3]
    assert fill2.quantity == 600 and filled.state is OrderState.FILLED and filled.filled == 1000
    assert fill1.trade_id == "102" and fill2.client_order_id == "c-1"
    market = out[4][0]
    assert (market.side, market.quantity, market.order_type) == (Side.SELL, 500, "market")
    canceled = out[5][0]
    assert canceled.state is OrderState.CANCELED and canceled.reason == "INSUFFICIENT_LIQUIDITY"
    assert canceled.instrument == "OANDA:GBP_USD" and canceled.quantity == 500  # from tracking
    rejected = out[6][0]
    assert rejected.state is OrderState.REJECTED and rejected.reason == "PRICE_PRECISION_EXCEEDED"
    assert rejected.instrument == "OANDA:USD_JPY"
    foreign = out[7][0]  # a stop-loss fill that this adapter did not place
    assert isinstance(foreign, LogEvent) and foreign.level == "warning"


def test_oanda_restored_order_filling_4_then_6_is_booked_as_10() -> None:
    from vietquant.runtime.oms import OrderManager

    broker = oanda.OandaPracticeBroker()
    broker.restore_orders(
        [RestoredOrder("OLD-1", "OANDA:EUR_USD", Side.BUY, Decimal(10), "limit", Decimal(1))]
    )
    oms = OrderManager()  # the order as the runtime restores it from the order journal
    restored, _ = oms.create(
        instrument="OANDA:EUR_USD", side=Side.BUY, quantity=Decimal(10), order_type="limit",
        price=Decimal(1), client_order_id="OLD-1",
    )  # fmt: skip
    for tx_id, units in (("6", "4"), ("7", "6")):  # a fill line carries no order size
        tx = {"type": "ORDER_FILL", "id": tx_id, "orderID": "5", "clientOrderID": "OLD-1",
              "instrument": "EUR_USD", "units": units, "price": "1",
              "time": "2026-12-18T10:00:00.000000000Z"}  # fmt: skip
        for event in broker.transaction_events(tx, 1):
            if isinstance(event, FillEvent):
                oms.on_fill(event)
            else:
                oms.on_order_event(event)  # type: ignore[arg-type]
    assert restored.filled == 10 and restored.state is OrderState.FILLED


def test_oanda_cancel_of_untracked_order_is_logged_not_guessed() -> None:
    events = oanda.OandaPracticeBroker().transaction_events(
        {
            "type": "ORDER_CANCEL",
            "orderID": "7",
            "clientOrderID": "ghost",
            "time": "2026-03-02T10:00:00.000000000Z",
            "reason": "CLIENT_REQUEST",
        },
        1,
    )
    assert len(events) == 1 and isinstance(events[0], LogEvent)


def test_oanda_submit_cancel_account_positions(monkeypatch: pytest.MonkeyPatch) -> None:
    oanda_env(monkeypatch)
    summary = (
        b'{"account":{"currency":"USD","balance":"100000.00","NAV":"100120.50",'
        b'"marginAvailable":"99000.25","marginUsed":"1120.25"}}'
    )
    positions = (
        b'{"positions":[{"instrument":"EUR_USD","pl":"12.5","long":{"units":"1000","averagePrice":"1.0840"},'
        b'"short":{"units":"0"}},{"instrument":"GBP_USD","pl":"-3","long":{"units":"0"},'
        b'"short":{"units":"-500","averagePrice":"1.2700"}},'
        b'{"instrument":"USD_JPY","long":{"units":"0"},"short":{"units":"0"}}]}'
    )
    fake = FakeRequest(b'{"orderCreateTransaction":{}}', b"{}", summary, positions)
    monkeypatch.setattr(oanda, "request", fake)
    broker = oanda.OandaPracticeBroker()

    async def flow() -> tuple[Any, Any]:
        await broker.submit(order(instrument="OANDA:EUR_USD", client_order_id="c/1"))
        await broker.cancel("c/1")
        return await broker.account(), await broker.positions()

    acct, pos = asyncio.run(flow())
    post, put = fake.calls[:2]
    account_path = "https://api-fxpractice.oanda.com/v3/accounts/101-001-0000000-001"
    assert (post["method"], post["url"]) == ("POST", f"{account_path}/orders")
    assert post["body"]["order"]["clientExtensions"]["id"] == "c/1"
    assert (put["method"], put["url"]) == ("PUT", f"{account_path}/orders/@c%2F1/cancel")
    assert (acct.cash, acct.equity, acct.buying_power, acct.margin_used) == (
        Decimal("100000.00"),
        Decimal("100120.50"),
        Decimal("99000.25"),
        Decimal("1120.25"),
    )
    assert [(p.instrument, p.quantity, p.average_price, p.realized_pnl) for p in pos] == [
        ("OANDA:EUR_USD", 1000, Decimal("1.0840"), Decimal("12.5")),
        ("OANDA:GBP_USD", -500, Decimal("1.2700"), Decimal(-3)),
    ]


def test_oanda_hedged_position_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    oanda_env(monkeypatch)
    hedged = (
        b'{"positions":[{"instrument":"EUR_USD","long":{"units":"10","averagePrice":"1.1"},'
        b'"short":{"units":"-5","averagePrice":"1.2"}}]}'
    )
    monkeypatch.setattr(oanda, "request", FakeRequest(hedged))
    with pytest.raises(AdapterError, match="hedged"):
        asyncio.run(oanda.OandaPracticeBroker().positions())


def test_oanda_http_400_becomes_rejected_event_with_venue_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    oanda_env(monkeypatch)
    url = "https://api-fxpractice.oanda.com/v3/accounts/x/orders"
    body = (
        '{"orderRejectTransaction":{"rejectReason":"INSUFFICIENT_MARGIN"},'
        '"errorMessage":"Insufficient margin"}'
    )
    monkeypatch.setattr(oanda, "request", FakeRequest(http_error("POST", url, 400, body)))
    broker = oanda.OandaPracticeBroker()

    async def flow() -> OrderEvent:
        await broker.submit(order(instrument="OANDA:EUR_USD"))
        return await anext(broker._pump.iterate())

    event = asyncio.run(flow())
    assert event.state is OrderState.REJECTED and event.reason == "Insufficient margin"
    assert not broker._orders  # a refused order is not tracked

    monkeypatch.setattr(oanda, "request", FakeRequest(http_error("POST", url, 401, "{}")))
    with pytest.raises(AdapterError, match="HTTP 401"):
        asyncio.run(oanda.OandaPracticeBroker().submit(order(instrument="OANDA:EUR_USD")))


@pytest.mark.parametrize("reply", [TransportError("reset"), b"{}"])
def test_oanda_lost_ack_keeps_tracking_for_a_late_cancel(monkeypatch, reply):
    oanda_env(monkeypatch)
    monkeypatch.setattr(oanda, "request", FakeRequest(reply))
    broker = oanda.OandaPracticeBroker()
    with pytest.raises(UnknownOutcome):
        asyncio.run(broker.submit(order(instrument="OANDA:EUR_USD")))
    (event,) = broker.transaction_events({"type": "ORDER_CANCEL", "clientOrderID": "c-1"}, 1)
    assert isinstance(event, OrderEvent) and event.state is OrderState.CANCELED
    assert event.instrument == "OANDA:EUR_USD" and event.quantity == 10


def test_oanda_broker_events_via_transactions_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    oanda_env(monkeypatch)
    seen: dict[str, Any] = {}

    async def fake_lines(url: str, headers: dict[str, str], **kw: Any):
        seen["url"] = url
        for tx in jsonl("oanda_transactions.jsonl"):
            yield tx
        yield RECONNECTED

    monkeypatch.setattr(oanda, "reconnecting_lines", fake_lines)
    events = asyncio.run(collect(oanda.OandaPracticeBroker().events()))
    assert seen["url"].endswith("/v3/accounts/101-001-0000000-001/transactions/stream")
    assert seen["url"].startswith("https://stream-fxpractice.oanda.com/")
    states = [e.state for e in events if isinstance(e, OrderEvent)]
    assert states == [
        OrderState.ACCEPTED,
        OrderState.PARTIALLY_FILLED,
        OrderState.FILLED,
        OrderState.ACCEPTED,
        OrderState.CANCELED,
        OrderState.REJECTED,
    ]
    assert isinstance(events[-1], LogEvent) and "reconnected" in events[-1].message


# --------------------------------------------------------------------------- yfinance


def test_yfinance_frame_rows_skip_nan_and_keep_prices_exact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pd = pytest.importorskip("pandas")
    np = pytest.importorskip("numpy")
    index = pd.DatetimeIndex(
        ["2026-03-02", "2026-03-03", "2026-03-04"], tz="America/New_York", name="Date"
    )
    frame = pd.DataFrame(
        {
            "Open": np.array([352.83, np.nan, 100.0], dtype="float32").astype("float64"),
            "High": [355.36, np.nan, 101.0],
            "Low": [349.67, np.nan, 99.5],
            "Close": [351.91, np.nan, 100.5],
            "Volume": [37407500, 0, 1200],
        },
        index=index,
    )
    calls: list[dict[str, Any]] = []

    class Ticker:
        def __init__(self, symbol: str) -> None:
            calls.append({"symbol": symbol})

        def history(self, **kwargs: Any) -> Any:
            calls[-1].update(kwargs)
            return frame

    monkeypatch.setattr(yfb, "_yfinance", lambda: SimpleNamespace(Ticker=Ticker))
    table = yfb.YFinanceData().bars("AAPL", "1d", at(2026, 3, 2), at(2026, 3, 6))
    # a New York daily bar closes at 16:00 EST (21:00 UTC in early March) of its own date, not at
    # the next midnight (which the engine would date on the following day); NaN bar skipped
    assert table["ts"] == (at(2026, 3, 2, 21), at(2026, 3, 4, 21))
    assert table["open"] == (352.83, 100.0)  # float32-widened 352.8299865... -> 352.83
    assert table["volume"] == (37407500.0, 1200.0)
    assert calls[0]["auto_adjust"] is False and calls[0]["interval"] == "1d"
    assert calls[0]["symbol"] == "AAPL"


def test_yfinance_rejects_unsupported_input_and_streaming() -> None:
    data = yfb.YFinanceData()
    with pytest.raises(ValueError, match="interval"):
        data.bars("AAPL", "1w", at(2026, 3, 2), at(2026, 3, 6))
    with pytest.raises(ValueError, match="symbol"):
        data.bars(" ", "1d", at(2026, 3, 2), at(2026, 3, 6))
    with pytest.raises(AdapterError, match="no streaming"):
        data.stream(["AAPL"], ["trades"])


def test_yfinance_frame_without_timezone_is_an_error() -> None:
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame(
        {"Open": [1.0], "High": [1.0], "Low": [1.0], "Close": [1.0], "Volume": [1]},
        index=pd.DatetimeIndex(["2026-03-02"]),
    )
    with pytest.raises(AdapterError, match="time zone"):
        yfb.frame_rows(frame, 86400)
    with pytest.raises(AdapterError, match="lacks columns"):
        yfb.frame_rows(frame.drop(columns=["Volume"]), 86400)


# --------------------------------------------------------------------------- FRED


def test_fred_series_drops_missing_sorts_and_keeps_vintage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FRED_API_KEY", "fred-test")
    fake = FakeRequest(fixture("fred_observations.json").encode())
    monkeypatch.setattr(fred, "request", fake)
    table = fred.FredData().series(
        "DGS10", date(2026, 1, 1), at(2026, 6, 1), realtime_start=date(2026, 11, 20)
    )
    assert table.columns == ("date", "value", "realtime_start")
    assert table["date"] == (date(2026, 1, 1), date(2026, 2, 1), date(2026, 4, 1))  # "." dropped
    assert table["value"] == (4.3, 4.25, 4.1)
    assert set(table["realtime_start"]) == {date(2026, 11, 20)}
    params = fake.calls[0]["params"]
    assert params["api_key"] == "fred-test" and params["series_id"] == "DGS10"
    assert (params["observation_start"], params["observation_end"]) == ("2026-01-01", "2026-06-01")
    assert params["realtime_start"] == "2026-11-20" and params["realtime_end"] is None
    assert "fred-test" not in repr(table)


def test_fred_vintages_of_one_date_come_in_publication_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # two vintages of one date in FRED's order (by realtime_start); the revision is smaller
    payload = {
        "observations": [
            {"realtime_start": "2024-02-13", "date": "2024-01-01", "value": "308.417"},
            {"realtime_start": "2025-02-12", "date": "2024-01-01", "value": "308.024"},
        ]
    }
    monkeypatch.setenv("FRED_API_KEY", "fred-test")
    monkeypatch.setattr(fred, "request", FakeRequest(json.dumps(payload).encode()))
    table = fred.FredData().series(
        "CPIAUCSL", realtime_start=date(1776, 7, 4), realtime_end=date(9999, 12, 31)
    )
    assert table["realtime_start"] == (date(2024, 2, 13), date(2025, 2, 12))
    assert table["value"] == (308.417, 308.024)


def test_fred_errors_are_clear(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(MissingCredentials, match="FRED_API_KEY"):
        fred.FredData().series("DGS10")
    monkeypatch.setenv("FRED_API_KEY", "fred-test")
    monkeypatch.setattr(
        fred, "request", FakeRequest(b'{"error_code": 400, "error_message": "Bad series"}')
    )
    with pytest.raises(AdapterError, match="Bad series"):
        fred.FredData().series("NOPE")
    with pytest.raises(ValueError, match="series_id"):
        fred.FredData().series(" ")
    with pytest.raises(ValueError, match="realtime_end"):
        fred.FredData().series("DGS10", realtime_end="2026-01-01")  # type: ignore[arg-type]
    with pytest.raises(AdapterError, match="not OHLCV"):
        fred.FredData().bars("DGS10", "1d", at(2026, 1, 1), at(2026, 2, 1))
    with pytest.raises(AdapterError, match="no streaming"):
        fred.FredData().stream(["DGS10"], ["trades"])


# --------------------------------------------------------------------------- live (opt-in)


@pytest.mark.skipif(not LIVE, reason="set VIETQUANT_LIVE_TESTS=1 for live provider checks")
def test_live_yfinance_daily_and_hourly_fx() -> None:
    now = datetime.now(UTC)
    daily = get_provider("yfinance").bars("AAPL", "1d", now - timedelta(days=14), now)
    assert len(daily) >= 5 and all(
        h >= low for h, low in zip(daily["high"], daily["low"], strict=True)
    )
    assert list(daily["ts"]) == sorted(daily["ts"]) and daily["ts"][-1] <= now
    fx = get_provider("yfinance").bars("EURUSD=X", "1h", now - timedelta(days=3), now)
    assert len(fx) > 10


@pytest.mark.skipif(not LIVE, reason="set VIETQUANT_LIVE_TESTS=1 for live provider checks")
def test_live_stooq_returns_csv_or_a_clear_gate_error() -> None:
    now = datetime.now(UTC)
    try:
        table = get_provider("stooq").bars("aapl.us", "1d", now - timedelta(days=14), now)
    except AdapterError as exc:
        assert "browser check" in str(exc)  # Stooq's JS gate; never bypassed
    else:
        assert len(table) >= 1 and table["ts"][-1] <= now + timedelta(days=1)


def test_yfinance_failures_become_adapter_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    class Ticker:
        def __init__(self, symbol: str) -> None:
            pass

        def history(self, **kwargs: Any) -> Any:
            raise RuntimeError("Too Many Requests")

    monkeypatch.setattr(yfb, "_yfinance", lambda: SimpleNamespace(Ticker=Ticker))
    with pytest.raises(AdapterError, match="'AAPL' failed: Too Many Requests"):
        yfb.YFinanceData().bars("AAPL", "1d", at(2026, 3, 2), at(2026, 3, 6))
