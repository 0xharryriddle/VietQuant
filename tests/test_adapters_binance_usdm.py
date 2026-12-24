"""Binance USD-M I/O shell: REST paging, stream orchestration, broker, with in-process fakes.

Fixtures: see ``test_adapters_binance_usdm_wire`` (captured public data and a synthetic user
stream).  HTTP and WebSocket are replaced by fakes; nothing here touches the network.
"""

from __future__ import annotations

import asyncio
import json
import time
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlsplit

import pytest

from vietquant import diagnostics as diag
from vietquant.adapters import _http
from vietquant.adapters._crypto import decode_decimal
from vietquant.adapters._ws import RECONNECTED
from vietquant.adapters.base import (
    AdapterError,
    MissingCredentials,
    OrderRequest,
    RestoredOrder,
    UnknownOutcome,
)
from vietquant.adapters.binance import sign
from vietquant.adapters.binance_usdm import (
    BinanceUsdmBroker,
    BinanceUsdmData,
    check_hosts,
    check_network,
)
from vietquant.adapters.binance_usdm_wire import UsdmBookSync
from vietquant.core.domain import Side
from vietquant.runtime.events import (
    AccountEvent,
    BookDelta,
    BookSnapshot,
    FillEvent,
    FundingEvent,
    LogEvent,
    OrderEvent,
    OrderState,
    PositionEvent,
    QuoteTick,
    TradeTick,
)

FIXTURES = Path(__file__).parent / "fixtures" / "binance_usdm"
T0 = datetime(2026, 12, 1, tzinfo=UTC)
KEY = "k" * 64
SECRET = "s3cr3t" + "x" * 58


def fixture(name: str) -> Any:
    return json.loads((FIXTURES / name).read_text(), parse_float=Decimal)


DEPTH = fixture("captured_depth.json")
MARKET = fixture("captured_market.json")
USER = fixture("synthetic_user.json")


def wire(obj: Any) -> Any:
    return decode_decimal(json.dumps(obj, default=str))


def collect(agen: Any) -> list[Any]:
    async def run() -> list[Any]:
        return [event async for event in agen]

    return asyncio.run(run())


def fake_sockets(scripts: dict[str, list[Any]], urls: list[str] | None = None):
    """Stand-in for ``_ws.stream_messages``: replays the script whose key is in the URL."""

    async def stream(url, subscribe=(), *, decode=None, on_connect=None, **kwargs):
        if urls is not None:
            urls.append(url)
        for key, messages in scripts.items():
            if f"/{key}/" in url:
                for message in messages:
                    yield message if message is RECONNECTED else wire(message)
                return
        raise AssertionError(url)

    return stream


def diff_message(symbol: str, data: dict[str, Any]) -> dict[str, Any]:
    return {"stream": f"{symbol.lower()}@depth@100ms", "data": data}


# ======================================================================================= data
def test_provider_info_and_selftests() -> None:
    info = BinanceUsdmData.info
    assert info.name == "binance-usdm" and info.markets == ("crypto.perp",)
    assert info.data and info.streaming and not info.trading and not info.requires_key
    broker = BinanceUsdmBroker.info
    assert broker.name == "binance-usdm-testnet" and broker.trading and broker.requires_key
    assert broker.env == ("BINANCE_USDM_TESTNET_API_KEY", "BINANCE_USDM_TESTNET_API_SECRET")
    assert BinanceUsdmData.selftest() == []
    assert BinanceUsdmBroker.selftest() == []


def test_constructor_validation() -> None:
    with pytest.raises(ValueError, match="interval"):
        BinanceUsdmData(bar_interval="1s")  # futures klines have no 1s (HTTP 400 on 2026-12-08)
    with pytest.raises(ValueError, match="depth_interval_ms"):
        BinanceUsdmData(depth_interval_ms=1000)
    with pytest.raises(ValueError, match="snapshot_limit"):
        BinanceUsdmData(snapshot_limit=2000)


def fake_klines(calls: list[dict[str, Any]], step_ms: int = 60_000, limit: int = 1000):
    def get_json(url: str, *, params: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        assert url.endswith("/fapi/v1/klines") and params is not None
        calls.append(dict(params))
        first = -(-params["startTime"] // step_ms) * step_ms
        opens = range(first, params["endTime"] + 1, step_ms)
        return [
            [t, "1", "2", "0.5", "1.5", "10", t + step_ms - 1, "0", 1, "0", "0", "0"] for t in opens
        ][: min(params["limit"], limit)]

    return get_json


NOW = datetime(2026, 12, 8, 4, 0, tzinfo=UTC)


def freeze(monkeypatch, moment: datetime = NOW) -> None:
    monkeypatch.setattr(
        "vietquant.adapters.binance_usdm.now_ns", lambda: int(moment.timestamp() * 10**9)
    )


def test_bars_stitch_pages_without_gaps_or_duplicates(monkeypatch) -> None:
    calls: list[dict[str, Any]] = []
    freeze(monkeypatch)
    monkeypatch.setattr(_http, "get_json", fake_klines(calls))
    end = T0 + timedelta(hours=40)  # 2400 one-minute bars: three pages
    table = BinanceUsdmData(requests_per_second=1000).bars("BTCUSDT", "1m", T0, end)
    stamps = table["ts"]
    assert len(stamps) == 2400 + 1 and len(calls) == 3
    assert stamps[0] == T0 and stamps[-1] == end
    assert all(b - a == timedelta(minutes=1) for a, b in zip(stamps, stamps[1:], strict=False))
    assert {c["limit"] for c in calls} == {1000} and calls[0]["symbol"] == "BTCUSDT"


def test_bars_only_return_closed_bars_and_parse_the_documented_row(monkeypatch) -> None:
    rows = MARKET["rest"]["klines_BTCUSDT_1m"]
    freeze(monkeypatch)
    monkeypatch.setattr(_http, "get_json", lambda url, **kw: rows)
    start = datetime.fromtimestamp(rows[0][0] / 1000, UTC)
    table = BinanceUsdmData().bars("BTCUSDT", "1m", start, NOW)
    assert len(table["ts"]) == len(rows)
    assert table["close"][0] == float(rows[0][4]) and table["volume"][0] == float(rows[0][5])
    assert table["ts"][0] == start + timedelta(minutes=1)  # stamped closeTime + 1 ms
    now_ms = int(NOW.timestamp() * 1000)
    closed = [
        now_ms - 120_000,
        "1",
        "2",
        "0.5",
        "1.5",
        "10",
        now_ms - 60_001,
        "0",
        1,
        "0",
        "0",
        "0",
    ]
    forming = [
        now_ms - 30_000,
        "1",
        "2",
        "0.5",
        "1.5",
        "10",
        now_ms + 29_999,
        "0",
        1,
        "0",
        "0",
        "0",
    ]
    monkeypatch.setattr(_http, "get_json", lambda url, **kw: [closed, forming])
    table = BinanceUsdmData().bars("BTCUSDT", "1m", T0, NOW + timedelta(days=1))
    assert len(table["ts"]) == 1  # the bar that closes in the future is not final
    with pytest.raises(ValueError, match="timezone-aware"):
        BinanceUsdmData().bars("BTCUSDT", "1m", datetime(2026, 1, 1), T0)
    with pytest.raises(ValueError, match="interval"):
        BinanceUsdmData().bars("BTCUSDT", "1s", T0, T0 + timedelta(hours=1))
    monkeypatch.setattr(_http, "get_json", lambda url, **kw: {"code": -1121})
    with pytest.raises(AdapterError, match="expected a list"):
        BinanceUsdmData().bars("BTCUSDT", "1m", T0, T0 + timedelta(hours=1))


def fake_funding(rows: list[dict[str, Any]], calls: list[dict[str, Any]], page: int = 5):
    def get_json(url: str, *, params: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        if url.endswith("/fapi/v1/fundingInfo"):
            return MARKET["rest"]["fundingInfo"]
        assert url.endswith("/fapi/v1/fundingRate") and params is not None
        calls.append(dict(params))
        chosen = [r for r in rows if params["startTime"] <= r["fundingTime"] <= params["endTime"]]
        return chosen[:page]

    return get_json


def test_funding_history_pages_and_marks_events_settled(monkeypatch) -> None:
    step = 8 * 3600 * 1000
    base = int(T0.timestamp() * 1000)
    rows = [
        {
            "symbol": "BTCUSDT",
            "fundingRate": "0.0001",
            "fundingTime": base + i * step,
            "markPrice": "47000.1",
        }
        for i in range(12)
    ]
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(_http, "get_json", fake_funding(rows, calls))
    monkeypatch.setattr("vietquant.adapters.binance_usdm._FUNDING_LIMIT", 5)
    events = BinanceUsdmData().funding_history("BTCUSDT", T0, T0 + timedelta(hours=8 * 11))
    assert [e.ts_event for e in events] == [r["fundingTime"] * 1_000_000 for r in rows]
    assert len(calls) == 3 and all(e.settled and e.interval_ns == 8 * 3600 * 10**9 for e in events)
    assert all(isinstance(e, FundingEvent) and e.rate == Decimal("0.0001") for e in events)
    # the window is inclusive on both ends and nothing outside it is returned
    inner = BinanceUsdmData().funding_history(
        "BTCUSDT", T0 + timedelta(hours=8), T0 + timedelta(hours=16)
    )
    assert len(inner) == 2


def test_symbol_info_and_rules_use_the_exchange_filters(monkeypatch) -> None:
    monkeypatch.setattr(_http, "get_json", lambda url, **kw: MARKET["rest"]["exchangeInfo"])
    data = BinanceUsdmData()
    info = data.symbol_info("BTCUSDT")
    assert info["tick_size"] == Decimal("0.10") and info["min_notional"] == Decimal(50)
    rules = data.rules("ETHUSDT")
    assert rules.id == "crypto.perp.ethusdt"
    assert rules.ticks.tick(Decimal(1500)) == Decimal("0.01")
    assert rules.lot_size == Decimal("0.001") and rules.max_order_quantity == Decimal(10000)
    assert rules.allow_short and any("min notional 20" in note for note in rules.notes)
    funding = {"BTCUSDT": 8 * 3600 * 10**9}
    monkeypatch.setattr(_http, "get_json", lambda url, **kw: MARKET["rest"]["fundingInfo"])
    assert data.funding_intervals()["BTCUSDT"] == funding["BTCUSDT"]
    monkeypatch.setattr(_http, "get_json", lambda url, **kw: {"x": 1})
    with pytest.raises(AdapterError, match="expected a list"):
        data.funding_intervals()


# ===================================================================================== streams
def test_stream_validates_arguments() -> None:
    data = BinanceUsdmData()
    with pytest.raises(ValueError, match="symbols"):
        data.stream([], ["trades"])
    for channels in (["bars"], []):
        with pytest.raises(AdapterError, match="support"):
            data.stream(["BTCUSDT"], channels)
    with pytest.raises(ValueError, match="symbol"):
        data.stream(["BTC USDT!"], ["trades"])


def test_stream_uses_the_routed_endpoints_and_maps_every_channel(monkeypatch) -> None:
    urls: list[str] = []
    stream = MARKET["stream"]
    scripts = {
        "market": [*stream["aggTrade"][:2], *stream["markPriceUpdate"][:1]],
        "public": [*stream["bookTicker"][:1]],
    }
    monkeypatch.setattr("vietquant.adapters._ws.stream_messages", fake_sockets(scripts, urls))
    monkeypatch.setattr(_http, "get_json", lambda url, **kw: MARKET["rest"]["fundingInfo"])
    events = collect(BinanceUsdmData().stream(["BTCUSDT"], ["trades", "quotes", "funding"]))
    assert sorted(urls) == [
        "wss://fstream.binance.com/market/stream?streams=btcusdt@aggTrade/btcusdt@markPrice@1s",
        "wss://fstream.binance.com/public/stream?streams=btcusdt@bookTicker",
    ]
    kinds = sorted(type(e).__name__ for e in events)
    assert kinds == ["FundingEvent", "QuoteTick", "TradeTick", "TradeTick"]
    funding = next(e for e in events if isinstance(e, FundingEvent))
    assert funding.interval_ns == 8 * 3600 * 10**9 and funding.mark_price is not None
    quote = next(e for e in events if isinstance(e, QuoteTick))
    symbol = MARKET["stream"]["bookTicker"][0]["data"]["s"]
    assert quote.instrument == f"BINANCE_USDM:{symbol}" and quote.ts_event > 0
    assert all(isinstance(e, TradeTick) for e in events if e.kind == "trade")


def depth_script(symbol: str, n: int | None = None) -> list[dict[str, Any]]:
    diffs = DEPTH[symbol]["diffs"]
    return [diff_message(symbol, d) for d in (diffs if n is None else diffs[:n])]


def fake_snapshots(snapshots: list[dict[str, Any]], requested: list[dict[str, Any]]):
    queue = list(snapshots)

    def get_json(url: str, *, params: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        assert url.endswith("/fapi/v1/depth")
        requested.append(dict(params or {}))
        return queue.pop(0)

    return get_json


def test_book_stream_syncs_captured_depth_without_a_gap(monkeypatch) -> None:
    requested: list[dict[str, Any]] = []
    snapshot = DEPTH["BTCUSDT"]["snapshot"]
    monkeypatch.setattr(_http, "get_json", fake_snapshots([snapshot], requested))
    scripts = {"public": depth_script("BTCUSDT")}
    monkeypatch.setattr("vietquant.adapters._ws.stream_messages", fake_sockets(scripts))
    events = collect(BinanceUsdmData().stream(["BTCUSDT"], ["book"]))
    snapshots = [e for e in events if isinstance(e, BookSnapshot)]
    deltas = [e for e in events if isinstance(e, BookDelta)]
    assert len(snapshots) == 1 and snapshots[0].sequence == snapshot["lastUpdateId"]
    assert not [e for e in events if isinstance(e, LogEvent)]  # zero gaps, zero resyncs
    assert requested == [{"symbol": "BTCUSDT", "limit": 1000}]
    assert deltas and deltas[0].sequence >= snapshot["lastUpdateId"]
    assert [d.sequence for d in deltas] == sorted(d.sequence for d in deltas)
    assert events[0] is snapshots[0]  # snapshot first, then deltas


def book_payload(symbol: str, upto: int) -> dict[str, Any]:
    """REST-style snapshot of the book as it stands after ``diffs[upto]`` (id = that diff's u)."""
    capture = DEPTH[symbol]
    sync = UsdmBookSync("X")
    sync.load_snapshot(capture["snapshot"], 0)
    for d in capture["diffs"][: upto + 1]:
        assert sync.feed(d, 0)[1] == "ok"
    return {
        "lastUpdateId": capture["diffs"][upto]["u"],
        "bids": [[str(p), str(q)] for p, q in sync.book.bids.items()],
        "asks": [[str(p), str(q)] for p, q in sync.book.asks.items()],
    }


def test_gap_and_reconnect_resync_from_a_fresh_snapshot(monkeypatch) -> None:
    diffs = DEPTH["BTCUSDT"]["diffs"]
    snap = DEPTH["BTCUSDT"]["snapshot"]
    first_ok = next(i for i, d in enumerate(diffs) if d["u"] >= snap["lastUpdateId"])
    lost = first_ok + 3  # diffs[lost] never arrives
    resync = book_payload("BTCUSDT", lost + 1)  # state after the diff that revealed the gap
    after_reconnect = book_payload("BTCUSDT", lost + 5)
    requested: list[dict[str, Any]] = []
    monkeypatch.setattr(
        _http, "get_json", fake_snapshots([snap, resync, after_reconnect], requested)
    )
    messages = [
        *(diff_message("BTCUSDT", d) for d in diffs[:lost]),
        diff_message("BTCUSDT", diffs[lost + 1]),  # gap: pu != previous u
        diff_message("BTCUSDT", diffs[lost + 2]),
        RECONNECTED,
        diff_message("BTCUSDT", diffs[lost + 5]),
        diff_message("BTCUSDT", diffs[lost + 6]),
    ]
    monkeypatch.setattr(
        "vietquant.adapters._ws.stream_messages", fake_sockets({"public": messages})
    )
    events = collect(BinanceUsdmData(snapshot_limit=500).stream(["BTCUSDT"], ["book"]))
    logs = [e for e in events if isinstance(e, LogEvent)]
    assert [e.sequence for e in events if isinstance(e, BookSnapshot)] == [
        snap["lastUpdateId"],
        resync["lastUpdateId"],
        after_reconnect["lastUpdateId"],
    ]
    assert len(logs) == 2
    assert "gap" in logs[0].message and logs[0].data["symbol"] == "BTCUSDT"
    assert logs[0].data["previous_final_update_id"] == str(diffs[lost + 1]["pu"])
    assert (
        f"pu {diffs[lost + 1]['pu']} != previous u {diffs[lost - 1]['u']}" in logs[0].data["reason"]
    )
    assert "reconnected" in logs[1].message
    assert all(r["limit"] == 500 for r in requested) and len(requested) == 3
    kinds = [type(e).__name__ for e in events]
    assert kinds.index("LogEvent") < kinds.index("BookSnapshot", 1)  # log, then the new snapshot
    deltas = [e for e in events if isinstance(e, BookDelta)]
    assert {d.sequence for d in deltas} >= {diffs[lost + 1]["u"], diffs[lost + 6]["u"]}
    assert diffs[lost]["u"] not in {d.sequence for d in deltas}  # the lost diff is not invented


def test_book_that_never_connects_raises(monkeypatch) -> None:
    diffs = DEPTH["BTCUSDT"]["diffs"]
    stale = {**DEPTH["BTCUSDT"]["snapshot"], "lastUpdateId": 1}  # always older than the stream
    monkeypatch.setattr(_http, "get_json", lambda url, **kw: stale)
    monkeypatch.setattr(
        "vietquant.adapters._ws.stream_messages",
        fake_sockets({"public": [diff_message("BTCUSDT", diffs[10])]}),
    )
    with pytest.raises(AdapterError, match="did not resync"):
        collect(BinanceUsdmData().stream(["BTCUSDT"], ["book"]))


def test_venue_errors_on_the_stream_raise(monkeypatch) -> None:
    scripts = {"market": [{"code": 3, "msg": "Invalid JSON"}]}
    monkeypatch.setattr("vietquant.adapters._ws.stream_messages", fake_sockets(scripts))
    with pytest.raises(AdapterError, match="stream error 3"):
        collect(BinanceUsdmData().stream(["BTCUSDT"], ["trades"]))


def test_diagnostics_count_messages_resyncs_and_time_decoding(monkeypatch) -> None:
    diag.reset()
    diag.enable()
    try:
        requested: list[dict[str, Any]] = []
        monkeypatch.setattr(
            _http, "get_json", fake_snapshots([DEPTH["ETHUSDT"]["snapshot"]], requested)
        )
        scripts = {"public": depth_script("ETHUSDT", 12)}
        monkeypatch.setattr("vietquant.adapters._ws.stream_messages", fake_sockets(scripts))
        collect(BinanceUsdmData().stream(["ETHUSDT"], ["book"]))
        snap = diag.snapshot()
    finally:
        diag.disable()
        diag.reset()
    counters = {(c["component"], c["metric"]): c["value"] for c in snap["counters"]}
    assert counters[("vietquant.adapters.binance_usdm", "messages")] == 12
    assert counters[("vietquant.adapters.binance_usdm", "book_resyncs")] == 1
    timings = {(t["component"], t["operation"]): t for t in snap["timings"]}
    assert timings[("vietquant.adapters.binance_usdm_wire", "book_feed")]["calls"] >= 11
    assert ("vietquant.adapters.binance_usdm", "snapshot_fetch") in timings
    assert all(t["layer"] == "engines" for t in snap["timings"])


# ==================================================================================== broker
def test_mainnet_gate() -> None:
    cap = Decimal(25)
    check_network("testnet", {}, None)
    for env, limit in (({}, cap), ({"VIETQUANT_ALLOW_MAINNET": "1"}, None),
                       ({"VIETQUANT_ALLOW_MAINNET": "1"}, Decimal(0)),
                       ({"VIETQUANT_ALLOW_MAINNET": "true"}, cap)):  # fmt: skip
        with pytest.raises(AdapterError):
            check_network("mainnet", env, limit)
    check_network("mainnet", {"VIETQUANT_ALLOW_MAINNET": "1"}, cap)
    with pytest.raises(AdapterError, match="network"):
        check_network("paper", {}, None)


def test_broker_defaults_to_the_testnet_and_gates_mainnet(monkeypatch) -> None:
    monkeypatch.delenv("VIETQUANT_ALLOW_MAINNET", raising=False)
    broker = BinanceUsdmBroker()
    assert broker.network == "testnet" and broker._base == "https://demo-fapi.binance.com"
    assert broker._ws_base == "wss://demo-fstream.binance.com"
    with pytest.raises(AdapterError, match="VIETQUANT_ALLOW_MAINNET"):
        BinanceUsdmBroker(network="mainnet", max_order_notional=100)
    monkeypatch.setenv("VIETQUANT_ALLOW_MAINNET", "1")
    with pytest.raises(AdapterError, match="max_order_notional"):
        BinanceUsdmBroker(network="mainnet")
    mainnet = BinanceUsdmBroker(network="mainnet", max_order_notional="100")
    assert mainnet._base == "https://fapi.binance.com" and mainnet.max_order_notional == 100
    assert mainnet._env == ("BINANCE_USDM_API_KEY", "BINANCE_USDM_API_SECRET")
    # real orders: only the testnet broker declares paper trading
    assert not mainnet.info.paper_trading and broker.info.paper_trading
    with pytest.raises(ValueError, match="recv_window"):
        BinanceUsdmBroker(recv_window_ms=0)


def order(**kw: Any) -> OrderRequest:
    base: dict[str, Any] = {
        "client_order_id": "vq-0001",
        "instrument": "BINANCE_USDM:BTCUSDT",
        "side": Side.BUY,
        "quantity": Decimal("0.010"),
        "order_type": "limit",
        "price": Decimal("47000.0"),
        "time_in_force": "post_only",
    }
    base.update(kw)
    return OrderRequest(**base)


class Venue:
    """A scripted fake of the futures REST API and the private WebSocket."""

    def __init__(self, monkeypatch, user_messages: list[Any] | None = None) -> None:
        monkeypatch.setenv("BINANCE_USDM_TESTNET_API_KEY", KEY)
        monkeypatch.setenv("BINANCE_USDM_TESTNET_API_SECRET", SECRET)
        self.requests: list[dict[str, Any]] = []
        self.responses: dict[str, list[Any]] = {}
        self.ws_urls: list[str] = []
        self.hedge = False
        self.streams: list[list[Any]] = [list(user_messages or [])]
        self.server_ms = int(time.time() * 1000) + 1500
        monkeypatch.setattr(_http, "request", self._request)
        monkeypatch.setattr("vietquant.adapters._ws.stream_messages", self._stream)

    def queue(self, method: str, path: str, *outcomes: Any) -> None:
        self.responses.setdefault(f"{method} {path}", []).extend(outcomes)

    def _request(self, method: str, url: str, *, params=None, headers=None, **kwargs: Any) -> bytes:
        parts = urlsplit(url)
        record = {
            "method": method,
            "path": parts.path,
            "query": dict(parse_qsl(parts.query, keep_blank_values=True)),
            "raw_query": parts.query,
            "host": parts.netloc,
            "params": dict(params or {}),
            "headers": dict(headers or {}),
        }
        self.requests.append(record)
        queued = self.responses.get(f"{method} {parts.path}")
        if queued:
            outcome = queued.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome if isinstance(outcome, bytes) else json.dumps(outcome).encode()
        defaults: dict[str, Any] = {
            "GET /fapi/v1/time": {"serverTime": self.server_ms},
            "GET /fapi/v1/positionSide/dual": {"dualSidePosition": self.hedge},
            "POST /fapi/v1/listenKey": {"listenKey": "LISTEN-KEY-1"},
            "PUT /fapi/v1/listenKey": {"listenKey": "LISTEN-KEY-1"},
            "DELETE /fapi/v1/listenKey": {},
            "GET /fapi/v1/premiumIndex": {"symbol": "BTCUSDT", "markPrice": "47000.00"},
            "POST /fapi/v1/order": USER["rest"]["new_order_ack"],
            "DELETE /fapi/v1/order": {"status": "CANCELED"},
            "DELETE /fapi/v1/allOpenOrders": {"code": 200, "msg": "done"},
            "GET /fapi/v1/openOrders": USER["rest"]["open_orders"],
            "GET /fapi/v3/positionRisk": USER["rest"]["position_risk_v3"],
            "GET /fapi/v3/account": USER["rest"]["account_v3"],
            "GET /fapi/v1/userTrades": [],
            "POST /fapi/v1/countdownCancelAll": {"symbol": "BTCUSDT", "countdownTime": "60000"},
        }
        return json.dumps(defaults[f"{method} {parts.path}"], default=str).encode()

    async def _stream(self, url, subscribe=(), *, decode=None, on_connect=None, **kwargs):
        self.ws_urls.append(url)
        if on_connect is not None:
            await on_connect(None)
        script = self.streams.pop(0) if self.streams else []
        for message in script:
            yield message if message is RECONNECTED else wire(message)
        await asyncio.Event().wait()

    def calls(self, method: str, path: str) -> list[dict[str, Any]]:
        return [r for r in self.requests if r["method"] == method and r["path"] == path]


def test_connect_needs_credentials_by_name(monkeypatch) -> None:
    monkeypatch.delenv("BINANCE_USDM_TESTNET_API_KEY", raising=False)
    monkeypatch.delenv("BINANCE_USDM_TESTNET_API_SECRET", raising=False)
    with pytest.raises(MissingCredentials, match="BINANCE_USDM_TESTNET_API_KEY"):
        asyncio.run(BinanceUsdmBroker().connect())
    monkeypatch.setenv("BINANCE_USDM_TESTNET_API_KEY", KEY)
    with pytest.raises(MissingCredentials, match="BINANCE_USDM_TESTNET_API_SECRET"):
        asyncio.run(BinanceUsdmBroker().connect())
    with pytest.raises(AdapterError, match="connect"):
        asyncio.run(BinanceUsdmBroker().submit(order()))


def test_connect_checks_mode_starts_the_listen_key_stream_and_closes(monkeypatch) -> None:
    venue = Venue(monkeypatch)

    async def main() -> None:
        broker = BinanceUsdmBroker()
        await broker.connect()
        assert 1000 < broker._offset_ms < 2000  # clock offset to the server measured at connect
        await broker.connect()  # idempotent
        await broker.close()
        assert [e async for e in broker.events()] == []  # closed: the iterator ends

    asyncio.run(main())
    assert venue.ws_urls == ["wss://demo-fstream.binance.com/private/ws/LISTEN-KEY-1"]
    assert len(venue.calls("POST", "/fapi/v1/listenKey")) == 1
    assert len(venue.calls("DELETE", "/fapi/v1/listenKey")) == 1
    key_calls = venue.calls("POST", "/fapi/v1/listenKey")[0]
    assert key_calls["headers"] == {"X-MBX-APIKEY": KEY} and key_calls["raw_query"] == ""
    assert all(r["host"] == "demo-fapi.binance.com" for r in venue.requests)
    mode = venue.calls("GET", "/fapi/v1/positionSide/dual")[0]
    signature = mode["query"].pop("signature")
    assert signature == sign(SECRET, mode["raw_query"].rsplit("&signature=", 1)[0])


def test_hedge_mode_is_refused(monkeypatch) -> None:
    venue = Venue(monkeypatch)
    venue.hedge = True
    with pytest.raises(AdapterError, match="Hedge Mode"):
        asyncio.run(BinanceUsdmBroker().connect())
    assert not venue.calls("POST", "/fapi/v1/listenKey")  # nothing started


def test_user_stream_events_are_decoded_in_order(monkeypatch) -> None:
    updates = USER["order_trade_update"]
    Venue(
        monkeypatch,
        [
            updates["new"],
            updates["partial_fill_maker"],
            USER["account_update"]["order"],
            {"result": None, "id": 1},
            updates["canceled"],
        ],
    )

    async def main() -> list[Any]:
        broker = BinanceUsdmBroker()
        await broker.connect()
        events = broker.events()
        got = [await asyncio.wait_for(anext(events), 2) for _ in range(7)]
        await broker.close()
        return got

    got = asyncio.run(main())
    assert [type(e).__name__ for e in got] == [
        "OrderEvent",
        "FillEvent",
        "OrderEvent",
        "AccountEvent",
        "PositionEvent",
        "PositionEvent",
        "OrderEvent",
    ]
    assert isinstance(got[0], OrderEvent) and got[0].state is OrderState.ACCEPTED
    assert isinstance(got[1], FillEvent) and got[1].liquidity == "maker"
    assert isinstance(got[3], AccountEvent) and isinstance(got[4], PositionEvent)
    assert SECRET not in json.dumps([e.to_dict() for e in got]) and KEY not in json.dumps(
        [e.to_dict() for e in got]
    )


def test_submit_signs_the_order_and_ack_latency_is_measured(monkeypatch) -> None:
    venue = Venue(monkeypatch)
    diag.reset()
    diag.enable()

    async def main() -> None:
        broker = BinanceUsdmBroker()
        await broker.connect()
        await broker.submit(order(tags={"reduce_only": "1"}))
        await broker.close()

    try:
        asyncio.run(main())
        snap = diag.snapshot()
    finally:
        diag.disable()
        diag.reset()
    (sent,) = venue.calls("POST", "/fapi/v1/order")
    assert sent["headers"] == {"X-MBX-APIKEY": KEY} and sent["params"] == {}
    query = dict(sent["query"])
    signature = query.pop("signature")
    unsigned = sent["raw_query"].rsplit("&signature=", 1)[0]
    assert signature == sign(SECRET, unsigned) and sent["raw_query"].endswith(signature)
    assert query["symbol"] == "BTCUSDT" and query["timeInForce"] == "GTX"
    assert query["reduceOnly"] == "true" and query["newClientOrderId"] == "vq-0001"
    assert query["recvWindow"] == "5000" and int(query["timestamp"]) > 1_700_000_000_000
    assert SECRET not in json.dumps(venue.requests)
    timings = {(t["component"], t["operation"]): t for t in snap["timings"]}
    assert timings[("vietquant.adapters.binance_usdm", "submit_ack")]["calls"] == 1
    counters = {c["metric"]: c["value"] for c in snap["counters"]}
    assert counters["orders_submitted"] == 1


def test_venue_refusals_become_rejected_events_and_other_errors_raise(monkeypatch) -> None:
    venue = Venue(monkeypatch)
    errors = USER["rest"]["errors"]
    base = "POST https://demo-fapi.binance.com/fapi/v1/order failed with HTTP"

    async def main() -> OrderEvent:
        broker = BinanceUsdmBroker()
        await broker.connect()
        events = broker.events()
        venue.queue(
            "POST",
            "/fapi/v1/order",
            AdapterError(f"{base} 400: {json.dumps(errors['insufficient_margin'])}"),
            AdapterError(f"{base} 400: {json.dumps(errors['bad_key'])}"),
            AdapterError(f"{base} 400: {json.dumps(errors['bad_timestamp'])}"),
            AdapterError(f"{base} 400: {json.dumps(errors['bad_signature'])}"),
            AdapterError(f"{base} 429: {{}}"),
            AdapterError(f"{base} 503: {json.dumps(errors['unknown_execution'])}"),
            AdapterError("POST https://x/fapi/v1/order failed: timed out"),
        )
        await broker.submit(order(client_order_id="vq-2"))
        rejected = await asyncio.wait_for(anext(events), 2)
        for client_id, pattern in [
            ("vq-3", "-2015.*testnet keys"),
            ("vq-4", "-1021.*clock"),
            ("vq-5", "-1022.*BINANCE_USDM_TESTNET_API_SECRET"),
            ("vq-6", "rate limit"),
            ("vq-7", "UNKNOWN.*open_orders"),
            ("vq-8", "timed out"),
        ]:
            with pytest.raises(AdapterError, match=pattern):
                await broker.submit(order(client_order_id=client_id))
        with pytest.raises(ValueError, match="time_in_force"):
            await broker.submit(order(time_in_force="day"))
        await broker.close()
        return rejected

    rejected = asyncio.run(main())
    assert rejected.state is OrderState.REJECTED and rejected.client_order_id == "vq-2"
    assert rejected.reason == "-2019: Margin is insufficient."
    assert SECRET not in json.dumps(venue.requests)


def test_post_only_and_fok_refusals_are_marked_as_the_orders_own_answers(monkeypatch) -> None:
    from vietquant.runtime.events import NO_MATCH, WOULD_TAKE

    venue = Venue(monkeypatch)
    base = "POST https://demo-fapi.binance.com/fapi/v1/order failed with HTTP 400:"
    unrecorded = "The order will not be recorded in the order history"
    gtx = {
        "code": -5022,
        "msg": "Due to the order could not be executed as maker, the Post Only order will be "
        f"rejected. {unrecorded}",
    }
    fok = {
        "code": -5021,
        "msg": "Due to the order could not be filled immediately, the FOK order has been "
        f"rejected. {unrecorded}",
    }
    margin = USER["rest"]["errors"]["insufficient_margin"]
    refusals = [AdapterError(f"{base} {json.dumps(e)}") for e in (gtx, fok, margin)]

    async def main() -> list[OrderEvent]:
        broker = BinanceUsdmBroker()
        await broker.connect()
        events = broker.events()
        venue.queue("POST", "/fapi/v1/order", *refusals)
        out = []
        for cid in ("maker", "fok", "big"):
            await broker.submit(order(client_order_id=cid))
            out.append(await asyncio.wait_for(anext(events), 2))
        await broker.close()
        return out

    refused = asyncio.run(main())
    assert [(e.client_order_id, e.state, e.reason_code) for e in refused] == [
        ("maker", OrderState.REJECTED, WOULD_TAKE),
        ("fok", OrderState.REJECTED, NO_MATCH),
        ("big", OrderState.REJECTED, ""),  # a margin refusal is a failure
    ]


def test_notional_cap_is_enforced_before_signing(monkeypatch) -> None:
    venue = Venue(monkeypatch)

    async def main() -> list[OrderEvent]:
        broker = BinanceUsdmBroker(max_order_notional=500)
        await broker.connect()
        events = broker.events()
        await broker.submit(order(client_order_id="ok", quantity=Decimal("0.010")))  # 470
        await broker.submit(order(client_order_id="big", quantity=Decimal("0.011")))  # 517
        big = await asyncio.wait_for(anext(events), 2)
        # a market order is priced with the public mark price (47000)
        await broker.submit(order(client_order_id="m1", order_type="market", price=None,
                                  quantity=Decimal("0.010"), time_in_force="ioc"))  # fmt: skip
        await broker.submit(order(client_order_id="m2", order_type="market", price=None,
                                  quantity=Decimal("0.020"), time_in_force="ioc"))  # fmt: skip
        m2 = await asyncio.wait_for(anext(events), 2)
        await broker.close()
        return [big, m2]

    big, m2 = asyncio.run(main())
    assert big.state is OrderState.REJECTED and big.client_order_id == "big"
    assert big.reason.startswith("max_order_notional") and "517" in big.reason
    assert m2.client_order_id == "m2" and m2.state is OrderState.REJECTED
    sent = [r["query"]["newClientOrderId"] for r in venue.calls("POST", "/fapi/v1/order")]
    assert sent == ["ok", "m1"]  # refused orders were never signed or sent
    marks = venue.calls("GET", "/fapi/v1/premiumIndex")
    assert len(marks) == 2 and all(
        m["query"] == {} and m["params"] == {"symbol": "BTCUSDT"} for m in marks
    )


def test_cancel_cancel_all_and_open_orders(monkeypatch) -> None:
    venue = Venue(monkeypatch)

    async def main() -> list[OrderEvent]:
        broker = BinanceUsdmBroker()
        await broker.connect()
        await broker.submit(order(client_order_id="vq-0001"))
        await broker.cancel("vq-0001")  # symbol remembered from submit
        await broker.cancel("vq-0009")  # unknown locally: found among the venue's open orders
        with pytest.raises(AdapterError, match="unknown order"):
            await broker.cancel("nope")
        await broker.cancel_all("BINANCE_USDM:BTCUSDT")
        await broker.cancel_all()  # all symbols: taken from openOrders
        with pytest.raises(ValueError, match="BINANCE_USDM"):
            await broker.cancel_all("BINANCE:BTCUSDT")
        orders = await broker.open_orders()
        await broker.open_orders("BINANCE_USDM:ETHUSDT")
        await broker.close()
        return orders

    orders = asyncio.run(main())
    assert [o.client_order_id for o in orders] == ["vq-0001", "vq-0009"]
    assert orders[1].state is OrderState.PARTIALLY_FILLED and orders[1].filled == Decimal("0.003")
    deletes = venue.calls("DELETE", "/fapi/v1/order")
    assert [(d["query"]["symbol"], d["query"]["origClientOrderId"]) for d in deletes] == [
        ("BTCUSDT", "vq-0001"),
        ("ETHUSDT", "vq-0009"),
    ]
    cancel_alls = venue.calls("DELETE", "/fapi/v1/allOpenOrders")
    assert [c["query"]["symbol"] for c in cancel_alls] == ["BTCUSDT", "BTCUSDT", "ETHUSDT"]
    last_open = venue.calls("GET", "/fapi/v1/openOrders")[-1]
    assert last_open["query"]["symbol"] == "ETHUSDT"
    assert all("signature" in c["query"] for c in deletes + cancel_alls)


def test_account_and_positions_for_reconciliation(monkeypatch) -> None:
    Venue(monkeypatch)

    async def main() -> tuple[Any, Any, list[str], list[str]]:
        broker = BinanceUsdmBroker()
        await broker.connect()
        account = await broker.account()
        positions = await broker.positions()
        agree = await broker.reconcile_open_orders(["vq-0001", "vq-0009"])
        differ = await broker.reconcile_open_orders(["vq-0001", "ghost"])
        await broker.close()
        return account, positions, agree, differ

    diag.reset()
    diag.enable()
    try:
        account, positions, agree, differ = asyncio.run(main())
        counters = {c["metric"]: c["value"] for c in diag.snapshot()["counters"]}
    finally:
        diag.disable()
        diag.reset()
    assert account.currency == "USDT" and account.cash == Decimal("126.72469206")
    assert account.equity == Decimal("126.62469206") and account.margin_used == Decimal("23.51")
    assert len(positions) == 1 and positions[0].quantity == Decimal("-0.010")
    assert agree == []
    assert len(differ) == 2 and counters["reconcile_mismatches"] == 2
    assert any("ghost" in line and "not open" in line for line in differ)


def test_expired_listen_key_rebuilds_the_stream_and_keepalive_runs(monkeypatch) -> None:
    updates = USER["order_trade_update"]
    venue = Venue(
        monkeypatch,
        [USER["other_user_events"]["listen_key_expired"]],
    )
    venue.streams.append([updates["new"]])  # the stream after the key was replaced
    venue.queue(
        "POST", "/fapi/v1/listenKey", {"listenKey": "LISTEN-KEY-1"}, {"listenKey": "LISTEN-KEY-2"}
    )

    async def main() -> list[Any]:
        broker = BinanceUsdmBroker(keepalive_s=0.01)
        await broker.connect()
        events = broker.events()
        got = [await asyncio.wait_for(anext(events), 3) for _ in range(3)]
        await broker.close()
        return got

    got = asyncio.run(main())
    assert isinstance(got[0], LogEvent) and "expired" in got[0].message
    assert isinstance(got[1], LogEvent) and "new listenKey" in got[1].message
    assert isinstance(got[2], OrderEvent)
    assert venue.ws_urls[:2] == [
        "wss://demo-fstream.binance.com/private/ws/LISTEN-KEY-1",
        "wss://demo-fstream.binance.com/private/ws/LISTEN-KEY-2",
    ]


def test_keepalive_pings_and_a_lost_key_rebuilds_the_stream(monkeypatch) -> None:
    venue = Venue(monkeypatch)
    venue.streams = [[], []]
    lost = AdapterError(
        "PUT https://demo-fapi.binance.com/fapi/v1/listenKey failed with HTTP 400: "
        '{"code":-1125,"msg":"This listenKey does not exist."}'
    )
    venue.queue("PUT", "/fapi/v1/listenKey", {"listenKey": "LISTEN-KEY-1"}, lost)
    venue.queue(
        "POST", "/fapi/v1/listenKey", {"listenKey": "LISTEN-KEY-1"}, {"listenKey": "LISTEN-KEY-2"}
    )

    async def main() -> Any:
        broker = BinanceUsdmBroker(keepalive_s=0.01)
        await broker.connect()
        for _ in range(200):
            if len(venue.ws_urls) >= 2:
                break
            await asyncio.sleep(0.01)
        event = await asyncio.wait_for(anext(broker.events()), 2)
        await broker.close()
        return event

    event = asyncio.run(main())
    assert len(venue.calls("PUT", "/fapi/v1/listenKey")) >= 2  # one ping worked, the next -1125
    assert venue.ws_urls[1].endswith("/LISTEN-KEY-2")  # -1125: a new key and a new connection
    assert isinstance(event, LogEvent) and "new listenKey" in event.message


def test_reconnect_is_reported_and_secrets_stay_out_of_errors(monkeypatch) -> None:
    Venue(monkeypatch, [RECONNECTED])

    async def main() -> Any:
        broker = BinanceUsdmBroker()
        await broker.connect()
        event = await asyncio.wait_for(anext(broker.events()), 2)
        await broker.close()
        return event

    event = asyncio.run(main())
    assert isinstance(event, LogEvent) and "reconcile" in event.message


def test_stream_error_text_hides_the_listen_key(monkeypatch) -> None:
    venue = Venue(monkeypatch)

    async def failing(url, subscribe=(), *, decode=None, on_connect=None, **kwargs):
        await on_connect(None)
        raise AdapterError(f"websocket {url} failed after 3 retries: boom")
        yield  # pragma: no cover

    monkeypatch.setattr("vietquant.adapters._ws.stream_messages", failing)
    real_sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda *_: real_sleep(0))  # no backoff in the test

    async def main() -> list[Any]:
        broker = BinanceUsdmBroker()
        await broker.connect()
        events = broker.events()
        got = [await asyncio.wait_for(anext(events), 3) for _ in range(2)]
        await broker.close()
        return got

    got = asyncio.run(main())
    texts = " ".join(e.message for e in got if isinstance(e, LogEvent))
    assert "LISTEN-KEY-1" not in texts and "<listenKey>" in texts
    assert venue.calls("POST", "/fapi/v1/listenKey")


# ============================================================================ safety regressions
def test_reduce_only_flag_is_sent_for_every_documented_spelling(monkeypatch) -> None:
    venue = Venue(monkeypatch)

    async def main() -> None:
        broker = BinanceUsdmBroker()
        await broker.connect()
        for i, tag in enumerate(["1", "true", "YES", "on"]):
            await broker.submit(order(client_order_id=f"ro-{i}", tags={"reduce_only": tag}))
        await broker.submit(order(client_order_id="plain"))
        await broker.close()

    asyncio.run(main())
    sent = {
        r["query"]["newClientOrderId"]: r["query"] for r in venue.calls("POST", "/fapi/v1/order")
    }
    assert all(sent[f"ro-{i}"]["reduceOnly"] == "true" for i in range(4))
    assert "reduceOnly" not in sent["plain"]


@pytest.mark.parametrize(
    ("network", "kwargs"),
    [
        ("testnet", {"base_url": "https://fapi.binance.com"}),
        ("testnet", {"ws_url": "wss://fstream.binance.com"}),
        ("testnet", {"base_url": "https://FAPI.binance.com/"}),
        ("testnet", {"base_url": "https://proxy.example.com"}),
        ("testnet", {"ws_url": "wss://localhost:9443"}),
        ("testnet", {"base_url": "http://demo-fapi.binance.com"}),
    ],
)
def test_real_money_or_unknown_hosts_are_refused_on_the_testnet_label(
    monkeypatch, network: str, kwargs: dict[str, str]
) -> None:
    monkeypatch.delenv("VIETQUANT_ALLOW_MAINNET", raising=False)
    with pytest.raises(AdapterError, match="host|URL"):
        BinanceUsdmBroker(network=network, **kwargs)


def test_hosts_follow_the_network_and_the_mainnet_gate(monkeypatch) -> None:
    monkeypatch.delenv("VIETQUANT_ALLOW_MAINNET", raising=False)
    for url in (
        "https://demo-fapi.binance.com",
        "https://testnet.binancefuture.com",
        "wss://stream.binancefuture.com",
    ):
        check_hosts("testnet", url)
        assert BinanceUsdmBroker(base_url=url if url.startswith("https") else None)
    # mainnet hosts need the mainnet label, and that label needs the env and a cap
    with pytest.raises(AdapterError, match="VIETQUANT_ALLOW_MAINNET"):
        BinanceUsdmBroker(
            network="mainnet", base_url="https://fapi.binance.com", max_order_notional=5
        )
    monkeypatch.setenv("VIETQUANT_ALLOW_MAINNET", "1")
    with pytest.raises(AdapterError, match="max_order_notional"):
        BinanceUsdmBroker(network="mainnet", base_url="https://fapi.binance.com")
    ok = BinanceUsdmBroker(
        network="mainnet", base_url="https://fapi.binance.com", max_order_notional=5
    )
    assert ok.network == "mainnet" and ok._base == "https://fapi.binance.com"
    # the testnet label stays refused for a mainnet host even when the env allows mainnet
    with pytest.raises(AdapterError, match="mainnet host"):
        BinanceUsdmBroker(base_url="https://fapi.binance.com", max_order_notional=5)


def test_notional_cap_uses_the_worst_expected_price(monkeypatch) -> None:
    venue = Venue(monkeypatch)  # mark price 47000
    tif = "gtc"
    # a sell limit far below the mark is marketable: 0.2 x max(4500, 47000) = 9400 > 5000
    sell_low = order(client_order_id="sell-low", side=Side.SELL, price=Decimal("4500"),
                     quantity=Decimal("0.2"), time_in_force=tif)  # fmt: skip
    # a sell limit above the mark is evaluated at its own price: 0.1 x 50000 = 5000 (== cap)
    sell_high = order(client_order_id="sell-high", side=Side.SELL, price=Decimal("50000"),
                      quantity=Decimal("0.1"), time_in_force=tif)  # fmt: skip
    # market orders add 3 %: 0.1 x 47000 x 1.03 = 4841 passes, 0.11 x 47000 x 1.03 = 5325 does not
    market = {"order_type": "market", "price": None, "time_in_force": "ioc"}
    m_ok = order(client_order_id="m-ok", side=Side.SELL, quantity=Decimal("0.1"), **market)
    m_big = order(client_order_id="m-big", side=Side.BUY, quantity=Decimal("0.11"), **market)

    async def main() -> list[OrderEvent]:
        broker = BinanceUsdmBroker(max_order_notional=5000)
        await broker.connect()
        events = broker.events()
        await broker.submit(sell_low)
        low = await asyncio.wait_for(anext(events), 2)
        await broker.submit(sell_high)
        await broker.submit(m_ok)
        await broker.submit(m_big)
        big = await asyncio.wait_for(anext(events), 2)
        await broker.close()
        return [low, big]

    low, big = asyncio.run(main())
    assert low.state is OrderState.REJECTED and low.client_order_id == "sell-low"
    assert "9400" in low.reason
    assert big.client_order_id == "m-big" and "5325" in big.reason
    sent = [r["query"]["newClientOrderId"] for r in venue.calls("POST", "/fapi/v1/order")]
    assert sent == ["sell-high", "m-ok"]


def test_an_order_that_cannot_be_priced_is_not_sent(monkeypatch) -> None:
    venue = Venue(monkeypatch)
    for bad in ({"markPrice": "0"}, {"nope": 1}, {"markPrice": "x"}):
        venue.queue("GET", "/fapi/v1/premiumIndex", bad)

    async def main() -> None:
        broker = BinanceUsdmBroker(max_order_notional=5000)
        await broker.connect()
        for cid in ("a", "b", "c"):
            with pytest.raises(AdapterError, match="no usable market price"):
                await broker.submit(order(client_order_id=cid, side=Side.SELL, time_in_force="gtc"))
        # a buy limit is bounded by its own price and needs no mark
        venue.queue("GET", "/fapi/v1/premiumIndex", {"nope": 1})
        await broker.submit(order(client_order_id="buy", time_in_force="gtc"))
        await broker.close()

    asyncio.run(main())
    assert [r["query"]["newClientOrderId"] for r in venue.calls("POST", "/fapi/v1/order")] == [
        "buy"
    ]


def test_cancel_all_attempts_every_symbol_and_reports_failures_once(monkeypatch) -> None:
    venue = Venue(monkeypatch)
    base = "DELETE https://demo-fapi.binance.com/fapi/v1/allOpenOrders failed with HTTP"
    venue.queue(
        "DELETE",
        "/fapi/v1/allOpenOrders",
        AdapterError(f'{base} 400: {{"code":-2011,"msg":"Unknown order sent."}}'),
        {"code": 200, "msg": "done"},
    )

    async def main() -> None:
        broker = BinanceUsdmBroker()
        await broker.connect()
        with pytest.raises(AdapterError, match=r"1 of 2 symbol\(s\): BTCUSDT: .*-2011"):
            await broker.cancel_all()
        await broker.close()

    asyncio.run(main())
    calls = venue.calls("DELETE", "/fapi/v1/allOpenOrders")
    assert [c["query"]["symbol"] for c in calls] == ["BTCUSDT", "ETHUSDT"]  # ETH still attempted


# ============================================================ live safety (RT-3/4/5/7/12/13, SEC-3)
def http_error(status: int, body: str = "") -> _http.TransportError | AdapterError:
    text = f"POST https://demo-fapi.binance.com/fapi/v1/order failed with HTTP {status}: {body}"
    return _http.TransportError(text) if status >= 500 else AdapterError(text)


def test_a_submit_timeout_or_5xx_is_an_unknown_outcome_and_the_order_stays_known(
    monkeypatch,
) -> None:
    from vietquant.adapters.base import UnknownOutcome

    venue = Venue(monkeypatch)
    venue.queue(
        "POST",
        "/fapi/v1/order",
        _http.TransportError("POST https://demo-fapi.binance.com/fapi/v1/order failed: timed out"),
        http_error(503, '{"code":-1007,"msg":"Timeout waiting for response from backend server."}'),
        http_error(400, '{"code":-1006,"msg":"Execution status unknown."}'),
        http_error(400, '{"code":-2019,"msg":"Margin is insufficient."}'),
    )

    async def main() -> list[Any]:
        broker = BinanceUsdmBroker()
        await broker.connect()
        events = broker.events()
        for cid in ("u-1", "u-2", "u-lost"):
            with pytest.raises(UnknownOutcome, match="UNKNOWN"):
                await broker.submit(order(client_order_id=cid))
        assert {"u-1", "u-2"} <= set(broker._symbols)  # still known: cancel() can address them
        await broker.submit(order(client_order_id="u-3"))  # a definite refusal
        refused = await asyncio.wait_for(anext(events), 2)
        await broker.close()
        return [refused]

    (refused,) = asyncio.run(main())
    assert refused.state is OrderState.REJECTED and "-2019" in refused.reason


def test_order_status_reports_the_order_or_none(monkeypatch) -> None:
    venue = Venue(monkeypatch)
    row = dict(USER["rest"]["open_orders"][0])
    venue.queue(
        "GET",
        "/fapi/v1/order",
        row,
        AdapterError(
            "GET https://demo-fapi.binance.com/fapi/v1/order failed with HTTP 400: "
            '{"code":-2013,"msg":"Order does not exist."}'
        ),
    )

    async def main() -> tuple[Any, Any]:
        broker = BinanceUsdmBroker()
        await broker.connect()
        found = await broker.order_status(order(client_order_id="vq-0001"))
        missing = await broker.order_status(order(client_order_id="nope"))
        await broker.close()
        return found, missing

    found, missing = asyncio.run(main())
    assert found.state is OrderState.ACCEPTED and found.client_order_id == "vq-0001"
    assert missing is None
    first, _ = venue.calls("GET", "/fapi/v1/order")
    assert (
        first["query"]["origClientOrderId"] == "vq-0001" and first["query"]["symbol"] == "BTCUSDT"
    )


def test_a_user_stream_that_gives_up_makes_events_raise_without_the_listen_key(
    monkeypatch,
) -> None:
    Venue(monkeypatch)

    async def failing(url, subscribe=(), *, decode=None, on_connect=None, **kwargs):
        await on_connect(None)
        raise AdapterError(f"websocket {url} failed after 3 retries: boom")
        yield  # pragma: no cover

    monkeypatch.setattr("vietquant.adapters._ws.stream_messages", failing)
    real_sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda *_: real_sleep(0))

    async def main() -> str:
        broker = BinanceUsdmBroker()
        await broker.connect()
        seen: list[Any] = []
        with pytest.raises(AdapterError) as caught:
            async for event in broker.events():
                seen.append(event)
        await broker.close()
        assert any(isinstance(e, LogEvent) and "stopped" in e.message for e in seen)
        return str(caught.value)

    text = asyncio.run(main())
    assert "user data stream stopped" in text and "LISTEN-KEY-1" not in text


def test_the_user_stream_label_hides_the_listen_key(monkeypatch) -> None:
    seen: dict[str, Any] = {}

    async def stream(url, subscribe=(), *, decode=None, on_connect=None, **kwargs):
        seen.update(kwargs)
        await on_connect(None)
        await asyncio.Event().wait()
        yield  # pragma: no cover

    venue = Venue(monkeypatch)
    monkeypatch.setattr("vietquant.adapters._ws.stream_messages", stream)

    async def main() -> None:
        broker = BinanceUsdmBroker()
        await broker.connect()
        await broker.close()

    asyncio.run(main())
    assert "LISTEN-KEY-1" not in seen["label"] and seen["max_reconnects"] == 3
    assert venue.calls("POST", "/fapi/v1/listenKey")


def trade_row(trade_id: int, order_id: int, qty: str = "0.004") -> dict[str, Any]:
    return {
        "symbol": "BTCUSDT", "id": trade_id, "orderId": order_id, "side": "BUY",
        "price": "47000.00", "qty": qty, "quoteQty": "188.0", "commission": "0.0376",
        "commissionAsset": "USDT", "time": 1796702901000, "buyer": True, "maker": True,
    }  # fmt: skip


def test_a_reconnect_fetches_the_fills_missed_in_the_gap(monkeypatch) -> None:
    updates = USER["order_trade_update"]
    venue = Venue(
        monkeypatch,
        [updates["new"], updates["partial_fill_maker"], RECONNECTED],
    )
    # the stream saw trade 109100866 (order 8886774); the gap held 109100867 and 109100868
    venue.queue(
        "GET",
        "/fapi/v1/userTrades",
        [trade_row(109100867, 8886774, "0.003"), trade_row(109100868, 8886774, "0.003")],
    )

    async def main() -> list[Any]:
        broker = BinanceUsdmBroker()
        await broker.connect()
        events = broker.events()
        got = [await asyncio.wait_for(anext(events), 2) for _ in range(5)]
        got.append(await asyncio.wait_for(anext(events), 2))
        await broker.close()
        return got

    got = asyncio.run(main())
    marker = next(e for e in got if isinstance(e, LogEvent))
    assert marker.data["state"] == "reconnected"
    fills = [e for e in got if isinstance(e, FillEvent)]
    assert [f.trade_id for f in fills] == ["109100866", "109100867", "109100868"]
    assert all(f.client_order_id == "vq-0001" for f in fills)  # mapped through the order id
    (call,) = venue.calls("GET", "/fapi/v1/userTrades")
    assert call["query"]["symbol"] == "BTCUSDT" and call["query"]["fromId"] == "109100867"


def test_missed_fill_recovery_without_a_known_trade_starts_at_connect_time(monkeypatch) -> None:
    updates = USER["order_trade_update"]
    venue = Venue(monkeypatch, [updates["new"], RECONNECTED])
    venue.queue("GET", "/fapi/v1/userTrades", [trade_row(5, 8886774)])

    async def main() -> Any:
        broker = BinanceUsdmBroker()
        broker._traded.add("BTCUSDT")  # a symbol this process traded
        await broker.connect()
        events = broker.events()
        got = [await asyncio.wait_for(anext(events), 2) for _ in range(3)]
        await broker.close()
        return got, broker._started_ms

    got, started = asyncio.run(main())
    assert any(isinstance(e, FillEvent) and e.trade_id == "5" for e in got)
    (call,) = venue.calls("GET", "/fapi/v1/userTrades")
    assert call["query"]["startTime"] == str(started) and "fromId" not in call["query"]


def test_a_missed_fill_of_an_unseen_order_asks_the_venue_for_its_client_id(monkeypatch) -> None:
    venue = Venue(monkeypatch, [RECONNECTED])
    venue.queue("GET", "/fapi/v1/userTrades", [trade_row(7, 555)])
    venue.queue("GET", "/fapi/v1/order", {"clientOrderId": "vq-late", "symbol": "BTCUSDT"})

    async def main() -> Any:
        broker = BinanceUsdmBroker()
        broker._traded.add("BTCUSDT")
        await broker.connect()
        events = broker.events()
        got = [await asyncio.wait_for(anext(events), 2) for _ in range(2)]
        await broker.close()
        return got

    got = asyncio.run(main())
    fill = next(e for e in got if isinstance(e, FillEvent))
    assert fill.client_order_id == "vq-late"
    (lookup,) = venue.calls("GET", "/fapi/v1/order")
    assert lookup["query"]["orderId"] == "555"


def test_dead_man_countdown_covers_every_traded_symbol_and_new_ones_on_first_submit(
    monkeypatch,
) -> None:
    venue = Venue(monkeypatch)

    async def main() -> None:
        broker = BinanceUsdmBroker()
        await broker.connect()
        with pytest.raises(ValueError, match="at least"):
            await broker.dead_man(5)
        await broker.dead_man(60, ["BINANCE_USDM:BTCUSDT"])
        await broker.dead_man(60, ["BINANCE_USDM:BTCUSDT"])  # the heartbeat
        await broker.submit(order(client_order_id="e-1", instrument="BINANCE_USDM:ETHUSDT"))
        await broker.dead_man(60, [])  # ETHUSDT is traded now: both are re-armed
        await broker.dead_man(None)
        await broker.close()

    asyncio.run(main())
    calls = [
        (c["query"]["symbol"], c["query"]["countdownTime"])
        for c in venue.calls("POST", "/fapi/v1/countdownCancelAll")
    ]
    order_at = [i for i, r in enumerate(venue.requests) if r["path"] == "/fapi/v1/order"][0]
    assert calls[:2] == [("BTCUSDT", "60000"), ("BTCUSDT", "60000")]
    # ETHUSDT's countdown was set before its first order went out
    eth_first = next(
        i for i, r in enumerate(venue.requests) if r["query"].get("symbol") == "ETHUSDT"
    )
    assert eth_first < order_at
    assert ("ETHUSDT", "60000") in calls and calls[-2:] == [("BTCUSDT", "0"), ("ETHUSDT", "0")]


def test_a_failed_countdown_stops_the_first_order_of_a_symbol(monkeypatch) -> None:
    venue = Venue(monkeypatch)

    async def main() -> None:
        broker = BinanceUsdmBroker()
        await broker.connect()
        await broker.dead_man(60, [])
        venue.queue(
            "POST",
            "/fapi/v1/countdownCancelAll",
            _http.TransportError("POST /fapi/v1/countdownCancelAll failed: timed out"),
        )
        with pytest.raises(AdapterError, match="countdownCancelAll.*not sent") as caught:
            await broker.submit(order(client_order_id="x-1"))
        # a refusal: the timeout was not on the order, which never left
        assert not isinstance(caught.value, (UnknownOutcome, _http.TransportError))
        await broker.close()

    asyncio.run(main())
    assert venue.calls("POST", "/fapi/v1/order") == []  # no order rests unprotected


def test_a_mark_price_timeout_refuses_the_order_unsent(monkeypatch) -> None:
    venue = Venue(monkeypatch)
    venue.queue(
        "GET",
        "/fapi/v1/premiumIndex",
        _http.TransportError("GET https://x/fapi/v1/premiumIndex failed: timed out"),
    )

    async def main() -> None:
        broker = BinanceUsdmBroker(max_order_notional=1000)
        await broker.connect()
        with pytest.raises(AdapterError, match="not sent") as caught:
            await broker.submit(order(order_type="market", price=None, time_in_force="ioc"))
        assert not isinstance(caught.value, (UnknownOutcome, _http.TransportError))
        await broker.close()

    asyncio.run(main())
    assert venue.calls("POST", "/fapi/v1/order") == []


def test_an_unreadable_success_reply_to_a_submit_is_an_unknown_outcome(monkeypatch) -> None:
    venue = Venue(monkeypatch)
    venue.queue("POST", "/fapi/v1/order", b"<html>gateway</html>")  # HTTP 200, not JSON

    async def main() -> None:
        broker = BinanceUsdmBroker()
        await broker.connect()
        with pytest.raises(UnknownOutcome, match="UNKNOWN.*invalid JSON"):
            await broker.submit(order())
        await broker.close()

    asyncio.run(main())
    assert len(venue.calls("POST", "/fapi/v1/order")) == 1  # never resent


def test_gap_recovery_skips_the_trades_the_start_snapshot_holds(monkeypatch) -> None:
    venue = Venue(monkeypatch)
    trades: list[dict[str, Any]] = []  # the venue's trades of BTCUSDT, filtered as Binance does
    answer = venue._request

    def request(method: str, url: str, **kwargs: Any) -> bytes:
        if urlsplit(url).path != "/fapi/v1/userTrades":
            return answer(method, url, **kwargs)
        answer(method, url, **kwargs)  # recorded
        query = dict(parse_qsl(urlsplit(url).query))
        start = int(query["startTime"])
        return json.dumps([t for t in trades if t["time"] >= start]).encode()

    monkeypatch.setattr(_http, "request", request)
    restored = RestoredOrder(
        "OLD-1", "BINANCE_USDM:BTCUSDT", Side.BUY, Decimal("0.008"), "limit", Decimal(47000),
        venue_order_id="7",
    )  # fmt: skip

    async def main() -> list[Any]:
        broker = BinanceUsdmBroker()
        broker.restore_orders([restored])
        await broker.connect()
        await broker.positions()  # the start snapshot the node seeds its ledger from
        seeded = broker._seeded_ms
        # trade 500 is in that snapshot; trade 501 came after it and the stream missed it
        trades.extend(
            [{**trade_row(500, 7), "time": seeded}, {**trade_row(501, 7), "time": seeded + 5}]
        )
        broker._gap("user data stream reconnected")
        await asyncio.gather(*broker._recovery)
        events = []
        while not broker._queue.empty():
            events.append(broker._queue.get_nowait())
        await broker.close()
        return events

    events = asyncio.run(main())
    fills = [e for e in events if isinstance(e, FillEvent)]
    assert [(f.trade_id, f.client_order_id) for f in fills] == [("501", "OLD-1")]
    assert venue.calls("GET", "/fapi/v1/order") == []  # the restored venue id named it


def test_finished_orders_are_pruned_from_the_symbol_map(monkeypatch) -> None:
    import vietquant.adapters.binance_usdm as module

    Venue(monkeypatch)
    monkeypatch.setattr(module, "_KEEP_FINISHED", 5)

    async def main() -> BinanceUsdmBroker:
        broker = BinanceUsdmBroker()
        await broker.connect()
        for i in range(20):
            await broker.submit(order(client_order_id=f"p-{i}"))
            broker._put(
                OrderEvent(
                    ts_event=1, ts_init=1, client_order_id=f"p-{i}",
                    instrument="BINANCE_USDM:BTCUSDT", state=OrderState.CANCELED, side=Side.BUY,
                    quantity=Decimal(1), order_type="limit", venue_order_id=str(i),
                )
            )  # fmt: skip
        await broker.close()
        return broker

    broker = asyncio.run(main())
    assert sorted(broker._symbols) == [f"p-{i}" for i in range(15, 20)]  # the 5 newest finished


def test_the_book_resync_snapshot_carries_the_ts_init_of_the_diff_that_triggered_it(
    monkeypatch,
) -> None:
    clock = iter(range(1000, 10**6, 7))
    monkeypatch.setattr("vietquant.adapters.binance_usdm.now_ns", lambda: next(clock))
    requested: list[dict[str, Any]] = []
    snapshot = DEPTH["BTCUSDT"]["snapshot"]
    diffs = DEPTH["BTCUSDT"]["diffs"]
    first = next(
        i for i, d in enumerate(diffs) if d["U"] <= snapshot["lastUpdateId"] <= d["u"]
    )  # the diff that both triggers the resync and bridges the snapshot
    monkeypatch.setattr(_http, "get_json", fake_snapshots([snapshot], requested))
    script = [diff_message("BTCUSDT", d) for d in diffs[first : first + 3]]
    monkeypatch.setattr("vietquant.adapters._ws.stream_messages", fake_sockets({"public": script}))
    events = collect(BinanceUsdmData().stream(["BTCUSDT"], ["book"]))
    (snap,) = [e for e in events if isinstance(e, BookSnapshot)]
    deltas = [e for e in events if isinstance(e, BookDelta)]
    # the bridging diff keeps its parse-time stamp, so the snapshot must carry the same one:
    # replay orders recordings by ts_init and has to apply the snapshot before that diff
    assert deltas and snap.ts_init == deltas[0].ts_init == 1000
    assert events[0] is snap
