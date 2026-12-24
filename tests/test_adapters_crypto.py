"""Crypto adapters: Binance (data + testnet broker), Coinbase, Kraken and the CCXT bridge.

Offline: wire payloads come from ``tests/fixtures/adapters/crypto`` (hand-made, mirroring the
documented formats) or small builders; HTTP and WebSocket are replaced by in-process fakes.
Live checks run only with ``VIETQUANT_LIVE_TESTS=1``.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
import types
import zlib
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from vietquant.adapters import _http, provider_info
from vietquant.adapters._crypto import (
    LocalBook,
    check_interval,
    decode_decimal,
    iso_to_ns,
    parse_interval,
)
from vietquant.adapters._ws import RECONNECTED
from vietquant.adapters.base import (
    AdapterError,
    MissingCredentials,
    OrderRequest,
    ProviderInfo,
    UnknownOutcome,
)
from vietquant.adapters.binance import (
    BinanceBookSync,
    BinanceData,
    BinanceTestnetBroker,
    decode_execution_report,
    decode_stream_message,
    order_params,
    parse_error,
    sign,
)
from vietquant.adapters.ccxt_bridge import CcxtData
from vietquant.adapters.coinbase import CoinbaseBookFeed, CoinbaseData, bar_event
from vietquant.adapters.kraken import KrakenData, KrakenFeed, book_checksum
from vietquant.core.domain import Side
from vietquant.runtime.events import (
    BarEvent,
    BookSnapshot,
    FillEvent,
    LogEvent,
    OrderEvent,
    OrderState,
    QuoteTick,
    TradeTick,
)

FIXTURES = Path(__file__).parent / "fixtures" / "adapters" / "crypto"
LIVE = pytest.mark.skipif(
    os.environ.get("VIETQUANT_LIVE_TESTS") != "1", reason="set VIETQUANT_LIVE_TESTS=1 for live runs"
)
T0 = datetime(2024, 1, 1, tzinfo=UTC)


def fixture(name: str) -> Any:
    return json.loads((FIXTURES / name).read_text(), parse_float=Decimal)


def wire(obj: Any) -> Any:
    """What ``stream_messages`` hands the adapter: JSON decoded with exact decimals."""
    return decode_decimal(json.dumps(obj, default=str))


def fake_stream(messages: list[Any], ws: Any = None, urls: list[Any] | None = None):
    """Stand-in for ``_ws.stream_messages`` replaying ``messages`` then ending."""

    async def stream(url, subscribe=(), *, decode=None, on_connect=None, **kwargs):
        if urls is not None:
            urls.append((url, list(subscribe)))
        if on_connect is not None:
            result = on_connect(ws)
            if asyncio.iscoroutine(result):
                await result
        for message in messages:
            yield message if message is RECONNECTED else wire(message)

    return stream


def collect(agen) -> list[Any]:
    async def run() -> list[Any]:
        return [event async for event in agen]

    return asyncio.run(run())


# ============================================================================== shared helpers
def test_interval_parsing_and_validation() -> None:
    assert parse_interval("1m") == 60
    assert parse_interval("4h") == 14400
    assert parse_interval("1w") == 604800
    for bad in ("", "m", "0m", "1x", "1.5h", "-1m", 5):
        with pytest.raises(ValueError, match="interval"):
            parse_interval(bad)  # type: ignore[arg-type]
    assert check_interval("5m", ("1m", "5m"), "x") == 300
    with pytest.raises(ValueError, match="does not support"):
        check_interval("2m", ("1m", "5m"), "x")


def test_iso_to_ns_keeps_nanoseconds_and_zones() -> None:
    assert iso_to_ns("1970-01-01T00:00:01Z") == 1_000_000_000
    assert iso_to_ns("2026-11-20T03:05:46.123456789Z") % 1_000_000_000 == 123_456_789
    assert iso_to_ns("2026-11-20T05:05:46.5+02:00") == iso_to_ns("2026-11-20T03:05:46.500000Z")


def test_windows_must_be_aware_and_ordered() -> None:
    data = BinanceData()
    with pytest.raises(ValueError, match="timezone-aware"):
        data.bars("BTCUSDT", "1m", datetime(2024, 1, 1), T0)
    with pytest.raises(ValueError, match="before end"):
        data.bars("BTCUSDT", "1m", T0, T0)
    with pytest.raises(ValueError, match="interval"):
        data.bars("BTCUSDT", "2x", T0, T0 + timedelta(hours=1))
    with pytest.raises(ValueError, match="symbol"):
        data.bars("BTC USDT!", "1m", T0, T0 + timedelta(hours=1))


def test_provider_infos_are_registered_and_honest() -> None:
    for name in ("binance", "binance-testnet", "coinbase", "kraken", "ccxt"):
        info = provider_info(name)
        assert isinstance(info, ProviderInfo) and info.name == name
        assert info.docs_url.startswith("https://") and info.terms_url.startswith("https://")
    assert provider_info("binance-testnet").env == (
        "BINANCE_TESTNET_API_KEY",
        "BINANCE_TESTNET_API_SECRET",
    )
    assert provider_info("ccxt").extras == ("providers",)
    assert "2026-11-20" in provider_info("ccxt").verified
    for name in ("binance", "coinbase", "kraken"):
        assert not provider_info(name).requires_key and "2026-11-20" in provider_info(name).verified


# ====================================================================================== Binance
def klines(open_ms: int, close_ms: int, price: str) -> list[Any]:
    return [open_ms, price, price, price, price, "1.0", close_ms, "1", 1, "1", "1", "0"]


def fake_binance_klines(calls: list[dict[str, Any]], step_ms: int = 60_000):
    def get_json(url: str, *, params: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        assert url.endswith("/api/v3/klines")
        assert params is not None
        calls.append(dict(params))
        first = -(-params["startTime"] // step_ms) * step_ms
        rows = []
        for open_ms in range(first, params["endTime"] + 1, step_ms):
            if len(rows) == params["limit"]:
                break
            rows.append(klines(open_ms, open_ms + step_ms - 1, str(open_ms // step_ms)))
        return rows

    return get_json


def test_binance_bars_stitch_pages_without_gaps_or_duplicates(monkeypatch) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(_http, "get_json", fake_binance_klines(calls))
    start, end = T0, T0 + timedelta(minutes=2500)
    table = BinanceData(requests_per_second=1000).bars("BTCUSDT", "1m", start, end)
    ts = table["ts"]
    assert len(table) == 2501  # every close in [start, end]
    assert ts[0] == start and ts[-1] == end
    assert all(b - a == timedelta(minutes=1) for a, b in zip(ts, ts[1:], strict=False))
    assert table["symbol"][0] == "BTCUSDT"
    assert len(calls) == 3 and all(c["limit"] == 1000 for c in calls)
    assert [c["startTime"] for c in calls][1] > calls[0]["startTime"]  # cursor advanced


def test_binance_bars_close_timestamp_and_closed_only(monkeypatch) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(_http, "get_json", fake_binance_klines(calls))
    now = datetime.now(UTC)
    table = BinanceData(requests_per_second=1000).bars(
        "BTC/USDT", "1m", now - timedelta(minutes=30), now + timedelta(hours=1)
    )
    assert max(table["ts"]) <= now  # the bar closing after now is still forming
    assert 28 <= len(table) <= 31
    # the bar opening at minute m closes at m + 1 min: close price index equals open minute
    first_close = table["ts"][0]
    assert table["close"][0] == int(first_close.timestamp() // 60) - 1


def test_binance_bars_parse_documented_row_and_filter_window(monkeypatch) -> None:
    rows = fixture("binance_klines.json")
    monkeypatch.setattr(_http, "get_json", lambda url, **kw: rows)
    start = datetime(2017, 7, 4, tzinfo=UTC)  # first row closes 2017-07-04T00:00:00Z exactly
    table = BinanceData().bars("BTCUSDT", "1d", start, datetime(2017, 7, 5, tzinfo=UTC))
    assert [t.day for t in table["ts"]] == [4, 5]
    assert table["open"][0] == pytest.approx(0.0163479)
    assert table["volume"][0] == pytest.approx(148976.11427815)


def test_binance_bars_reject_malformed_rows(monkeypatch) -> None:
    monkeypatch.setattr(_http, "get_json", lambda url, **kw: [[1, "x"]])
    with pytest.raises(AdapterError, match="malformed"):
        BinanceData().bars("BTCUSDT", "1m", T0, T0 + timedelta(hours=1))
    monkeypatch.setattr(_http, "get_json", lambda url, **kw: {"code": -1121})
    with pytest.raises(AdapterError, match="expected a list"):
        BinanceData().bars("BTCUSDT", "1m", T0, T0 + timedelta(hours=1))


def test_binance_symbol_info_gives_tick_and_lot_and_rules(monkeypatch) -> None:
    monkeypatch.setattr(_http, "get_json", lambda url, **kw: fixture("binance_exchange_info.json"))
    data = BinanceData()
    info = data.symbol_info("btcusdt")
    assert info["tick_size"] == Decimal("0.01") and info["lot_size"] == Decimal("0.00001")
    assert info["min_notional"] == Decimal(5) and info["quote"] == "USDT"
    rules = data.rules("BTCUSDT")
    assert rules.id == "crypto.spot.btcusdt" and rules.lot_size == Decimal("0.00001")
    monkeypatch.setattr(_http, "get_json", lambda url, **kw: {"symbols": []})
    with pytest.raises(AdapterError, match="unexpected payload"):
        data.symbol_info("BTCUSDT")


def test_binance_stream_message_mapping() -> None:
    msgs = fixture("binance_stream.json")
    maker = decode_stream_message(msgs["trade_buyer_maker"], 7)[0]
    taker = decode_stream_message(msgs["trade_buyer_taker"], 7)[0]
    assert isinstance(maker, TradeTick) and maker.instrument == "BINANCE:BNBBTC"
    assert maker.aggressor is Side.SELL and taker.aggressor is Side.BUY  # m = buyer is maker
    assert maker.ts_event == 1672515782136 * 1_000_000 and maker.trade_id == "12345"
    assert taker.price == Decimal("0.00101") and taker.size == Decimal("2.5")

    quote = decode_stream_message(msgs["book_ticker"], 99)[0]
    assert isinstance(quote, QuoteTick) and quote.ts_event == 99  # spot bookTicker has no time
    assert (quote.bid, quote.ask_size) == (Decimal("25.3519"), Decimal("40.66"))

    assert decode_stream_message(msgs["kline_open"], 1) == []  # forming bar
    bar = decode_stream_message(msgs["kline_closed"], 1)[0]
    assert isinstance(bar, BarEvent) and bar.interval == "1m"
    assert bar.ts_event == 1672515840000 * 1_000_000  # closeTime + 1 ms
    assert (bar.open, bar.high, bar.low, bar.close) == (
        Decimal("0.001"),
        Decimal("0.0025"),
        Decimal("0.0015"),
        Decimal("0.002"),
    )
    with pytest.raises(AdapterError, match="malformed"):
        decode_stream_message({"e": "trade", "s": "X"}, 1)


def diff(first: int, last: int, bids: list[list[str]] = (), asks: list[list[str]] = ()) -> dict:  # type: ignore[assignment]
    return {
        "e": "depthUpdate",
        "E": 1672515782136,
        "s": "BTCUSDT",
        "U": first,
        "u": last,
        "b": [list(x) for x in bids],
        "a": [list(x) for x in asks],
    }


def test_binance_book_sync_follows_documented_procedure() -> None:
    sync = BinanceBookSync("BINANCE:BTCUSDT")
    assert sync.feed(wire(diff(99, 101)), 5) == ([], "need_snapshot")
    snap = sync.load_snapshot(wire(fixture("binance_stream.json")["depth_snapshot"]), 5)
    assert isinstance(snap, BookSnapshot) and snap.sequence == 100
    assert [level.price for level in snap.bids] == [Decimal(10), Decimal(9)]
    assert sync.feed(wire(diff(90, 100)), 5) == ([], "ok")  # entirely before the snapshot: dropped
    events, status = sync.feed(wire(diff(99, 102, [["10", "0"], ["9.5", "4"]], [["11", "2"]])), 5)
    assert status == "ok" and sync.last_id == 102  # straddles lastUpdateId + 1: accepted
    assert [(e.side, e.price, e.size, e.sequence) for e in events] == [
        (Side.BUY, Decimal(10), Decimal(0), 102),
        (Side.BUY, Decimal("9.5"), Decimal(4), 102),
        (Side.SELL, Decimal(11), Decimal(2), 102),
    ]
    assert Decimal(10) not in sync.book.bids and sync.book.bids[Decimal("9.5")] == 4
    assert sync.feed(wire(diff(103, 103)), 5)[1] == "ok"
    events, status = sync.feed(wire(diff(105, 106)), 5)  # 104 missing
    assert (events, status) == ([], "gap")
    assert sync.feed(wire(diff(107, 108)), 5)[1] == "need_snapshot"  # nothing applied until resync


def test_binance_book_sync_rejects_a_too_old_snapshot() -> None:
    sync = BinanceBookSync("BINANCE:BTCUSDT")
    sync.load_snapshot(wire(fixture("binance_stream.json")["depth_snapshot"]), 1)
    assert sync.feed(wire(diff(150, 160)), 1) == ([], "gap")  # first diff starts after 101


def test_binance_stream_resyncs_on_gap_and_reconnect(monkeypatch) -> None:
    snapshots = iter([100, 120, 125])
    requested: list[dict[str, Any]] = []

    def get_json(url: str, *, params: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        assert url.endswith("/api/v3/depth")
        requested.append(dict(params or {}))
        return {"lastUpdateId": next(snapshots), "bids": [["10", "1"]], "asks": [["11", "1"]]}

    def wrap(data: dict[str, Any]) -> dict[str, Any]:
        return {"stream": "btcusdt@depth@100ms", "data": data}

    messages = [
        wrap(diff(99, 101, [["10", "2"]])),
        wrap(diff(102, 103, [["10", "3"]])),
        wrap(diff(110, 111, [["10", "4"]])),  # gap
        RECONNECTED,
        wrap(diff(125, 126, [["10", "5"]])),
        {"stream": "btcusdt@trade", "data": fixture("binance_stream.json")["trade_buyer_taker"]},
    ]
    urls: list[Any] = []
    monkeypatch.setattr("vietquant.adapters._ws.stream_messages", fake_stream(messages, urls=urls))
    monkeypatch.setattr(_http, "get_json", get_json)
    events = collect(BinanceData().stream(["BTC/USDT"], ["book", "trades"]))
    kinds = [e.kind for e in events]
    assert kinds == [
        "book",  # snapshot 100
        "book_delta",
        "book_delta",
        "log",  # gap
        "book",  # snapshot 120 (diff 110-111 is older and dropped)
        "log",  # reconnect
        "book",  # snapshot 125
        "book_delta",
        "trade",
    ]
    logs = [e for e in events if isinstance(e, LogEvent)]
    assert "gap" in logs[0].message and logs[0].data["symbol"] == "BTCUSDT"
    assert "reconnected" in logs[1].message
    assert [e.sequence for e in events if isinstance(e, BookSnapshot)] == [100, 120, 125]
    assert all(r["limit"] == 1000 and r["symbol"] == "BTCUSDT" for r in requested)
    assert urls[0][0].endswith("streams=btcusdt@depth@100ms/btcusdt@trade")


def test_binance_stream_validates_channels_and_stops_when_book_never_syncs(monkeypatch) -> None:
    with pytest.raises(AdapterError, match="support"):
        BinanceData().stream(["BTCUSDT"], ["status"])
    with pytest.raises(ValueError, match="symbols"):
        BinanceData().stream([], ["trades"])
    monkeypatch.setattr(
        _http, "get_json", lambda *a, **k: {"lastUpdateId": 1, "bids": [], "asks": []}
    )
    stuck = [{"stream": "s", "data": diff(500, 600)}]  # snapshot always older than the diff
    monkeypatch.setattr("vietquant.adapters._ws.stream_messages", fake_stream(stuck))
    with pytest.raises(AdapterError, match="did not resync"):
        collect(BinanceData().stream(["BTCUSDT"], ["book"]))


def test_binance_signing_matches_documented_example() -> None:
    secret = "NhqPtmdSJYdKjVHjA7PZj4Mge3R5YNiP1e3UZjInClVN65XAbvqqM6A7H5fATj0j"
    query = (
        "symbol=LTCBTC&side=BUY&type=LIMIT&timeInForce=GTC&quantity=1&price=0.1"
        "&recvWindow=5000&timestamp=1499827319559"
    )
    assert sign(secret, query) == (
        "c8db56825ae71d6d79447849e617115f4a920fa2acdcab2b053c4b2838bd6b71"
    )


def request(**overrides: Any) -> OrderRequest:
    base: dict[str, Any] = {
        "client_order_id": "vq-1",
        "instrument": "BINANCE:BTCUSDT",
        "side": Side.BUY,
        "quantity": Decimal("0.5"),
        "order_type": "limit",
        "price": Decimal("60000.10"),
        "time_in_force": "gtc",
    }
    base.update(overrides)
    return OrderRequest(**base)


def test_order_params_map_types_and_reject_unsupported_input() -> None:
    limit = order_params(request())
    assert limit == {
        "symbol": "BTCUSDT",
        "side": "BUY",
        "quantity": "0.5",
        "newClientOrderId": "vq-1",
        "newOrderRespType": "ACK",
        "price": "60000.10",
        "type": "LIMIT",
        "timeInForce": "GTC",
    }
    market = order_params(request(order_type="market", price=None, side=Side.SELL))
    assert market["type"] == "MARKET" and market["side"] == "SELL" and "price" not in market
    assert order_params(request(order_type="limit_maker"))["type"] == "LIMIT_MAKER"
    assert order_params(request(quantity=Decimal("1E+1")))["quantity"] == "10"
    for bad, message in (
        (request(time_in_force="day"), "no 'day'"),
        (request(price=None), "needs a positive price"),
        (request(order_type="stop"), "order_type"),
        (request(quantity=Decimal(0)), "quantity"),
        (request(client_order_id="has space"), "client_order_id"),
        (request(instrument="NYSE:BTCUSDT"), "BINANCE"),
    ):
        with pytest.raises(ValueError, match=message):
            order_params(bad)


def test_binance_error_mapping() -> None:
    body = '{"code":-2010,"msg":"Account has insufficient balance for requested action."}'
    exc = AdapterError(
        f"POST https://testnet.binance.vision/api/v3/order failed with HTTP 400: {body}"
    )
    assert parse_error(exc) == (
        400,
        -2010,
        "Account has insufficient balance for requested action.",
    )
    assert parse_error(AdapterError("GET https://x failed: timed out")) == (
        None,
        None,
        "GET https://x failed: timed out",
    )
    assert parse_error(AdapterError("GET https://x failed with HTTP 502: <html>")) == (
        502,
        None,
        "<html>",
    )


def test_execution_report_mapping() -> None:
    reports = {k: v["event"] for k, v in fixture("binance_execution_reports.json").items()}
    new = decode_execution_report(reports["new"], 1)
    assert len(new) == 1 and new[0].state is OrderState.ACCEPTED
    assert new[0].client_order_id == "mUvoqJxFIILMdfAW5iGSOW" and new[0].venue_order_id == "4293153"
    assert new[0].price == Decimal("0.10264410") and new[0].order_type == "limit"

    # the documented example trades ETHBTC: the account's cash is BTC
    fill, order = decode_execution_report(reports["partial_fill"], 1, quote_currency="BTC")
    assert isinstance(fill, FillEvent) and isinstance(order, OrderEvent)
    assert (fill.price, fill.quantity, fill.liquidity, fill.trade_id) == (
        Decimal("0.10264000"),
        Decimal("0.4"),
        "maker",
        "77",
    )
    # paid in ETH, the coin bought: taken out of the ETH bought, worth n * L in BTC
    assert fill.fee == Decimal("0.00000040") * Decimal("0.10264000")
    assert (fill.fee_instrument, fill.fee_quantity) == ("BINANCE:ETHBTC", Decimal("0.0000004"))
    assert order.state is OrderState.PARTIALLY_FILLED and order.filled == Decimal("0.4")

    logged: set[str] = set()
    warn, fill2, order2 = decode_execution_report(
        reports["filled_bnb_fee"], 1, logged, quote_currency="BTC"
    )
    assert isinstance(warn, LogEvent) and warn.data["asset"] == "BNB"
    assert fill2.fee == 0 and fill2.liquidity == "taker"  # BNB cannot be priced: not invented
    assert (fill2.fee_instrument, fill2.fee_quantity) == ("BINANCE:BNBBTC", Decimal("0.001"))
    assert order2.state is OrderState.FILLED and order2.filled == Decimal(1)
    again = decode_execution_report(reports["filled_bnb_fee"], 1, logged, quote_currency="BTC")
    assert [type(e) for e in again] == [FillEvent, OrderEvent]  # the coin is named once
    assert again[0].fee_quantity == Decimal("0.001")  # and every commission still reported

    (canceled,) = decode_execution_report(reports["canceled"], 1)
    assert canceled.state is OrderState.CANCELED
    assert canceled.client_order_id == "my-sell-order"  # 'C' names the canceled order

    (rejected,) = decode_execution_report(reports["rejected"], 1)
    assert rejected.state is OrderState.REJECTED and rejected.reason == "INSUFFICIENT_BALANCES"
    assert rejected.price is None and rejected.order_type == "market"
    assert decode_execution_report(reports["pending_cancel"], 1) == []
    with pytest.raises(AdapterError, match="malformed"):
        decode_execution_report({"X": "NEW"}, 1)


def test_a_commission_in_the_coin_bought_leaves_the_ledger_with_the_balance() -> None:
    from test_runtime_reconcile import T0, StubVenue, venue_position

    from vietquant.markets.crypto import spot_for
    from vietquant.runtime.kernel import Runtime
    from vietquant.runtime.reconcile import ReconcileConfig

    btc = "BINANCE:BTCUSDT"
    rt = Runtime(
        rules={"*": spot_for("0.01", "0.01")},
        venue=StubVenue(),
        initial_cash=Decimal(1000),
        reconcile=ReconcileConfig.from_dict({"confirmations": 1, "position_tolerance": "0"}),
    )
    rt.start(T0)

    def trade(cid: str, side: str, qty: str, price: str, fee: str, coin: str, n: int) -> None:
        report = {"e": "executionReport", "s": "BTCUSDT", "c": cid, "C": "", "S": side,
                  "o": "LIMIT", "f": "GTC", "q": qty, "p": price, "x": "TRADE", "X": "FILLED",
                  "r": "NONE", "i": n, "l": qty, "z": qty, "L": price, "n": fee, "N": coin,
                  "T": T0 // 1_000_000, "t": n, "m": False}  # fmt: skip
        for event in decode_execution_report(report, T0):
            rt._on_venue_event(event)

    buy = rt.submit_order("s", btc, Side.BUY, Decimal(1), "limit", Decimal(100))
    trade(buy, "BUY", "1", "100", "0.001", "BTC", 1)
    assert rt.oms.get(buy).state is OrderState.FILLED  # the order filled its whole quantity
    # the account holds 1 - 0.001 BTC and paid 1 * 100 USDT; the fee is worth 0.001 * 100
    assert rt.accounting.quantity(btc) == Decimal("0.999")
    assert (rt.accounting.cash, rt.accounting.fees_paid) == (Decimal(900), Decimal("0.1"))

    sell = rt.submit_order("s", btc, Side.SELL, Decimal("0.99"), "limit", Decimal(110))
    trade(sell, "SELL", "0.99", "110", "0.1089", "USDT", 2)  # the 0.999 held, down to the lot
    assert rt.accounting.quantity(btc) == Decimal("0.009")
    assert rt.accounting.cash == Decimal("1008.7911")  # 900 + 0.99 * 110 - 0.1089
    # the 0.009 under one lot is what the account reports: no drift at tolerance 0
    assert rt.reconcile("binance-testnet", [], [venue_position(btc, "0.009", "0")]).clean
    assert not rt.risk.killed


def test_a_maker_order_that_would_take_is_refused_as_its_own_answer(monkeypatch) -> None:
    from vietquant.runtime.events import WOULD_TAKE

    refusal = AdapterError(
        "POST https://x/api/v3/order failed with HTTP 400: "
        '{"code":-2010,"msg":"Order would immediately match and take."}'
    )
    orders, _ = _submit_through_venue(monkeypatch, [refusal])
    assert [(o.state, o.reason_code) for o in orders] == [(OrderState.REJECTED, WOULD_TAKE)]


def test_self_trade_prevention_and_ioc_expiries_are_the_orders_own_answers() -> None:
    from vietquant.runtime.events import NO_MATCH, SELF_TRADE

    new = {k: v["event"] for k, v in fixture("binance_execution_reports.json").items()}["new"]
    stp = dict(new, x="TRADE_PREVENTION", X="EXPIRED_IN_MATCH")
    ioc = dict(new, x="EXPIRED", X="EXPIRED", f="IOC")
    market = dict(new, x="EXPIRED", X="EXPIRED", o="MARKET")
    codes = [decode_execution_report(r, 1)[0].reason_code for r in (stp, ioc, market)]
    assert codes == [SELF_TRADE, NO_MATCH, ""]


def test_a_trade_under_an_unmapped_order_status_keeps_its_fill_and_is_named_once() -> None:
    reports = {k: v["event"] for k, v in fixture("binance_execution_reports.json").items()}
    paused = dict(reports["partial_fill"], X="PAUSED")  # a status this adapter does not map
    logged: set[str] = set()
    fill, warn = decode_execution_report(paused, 1, logged, quote_currency="BTC")
    assert isinstance(fill, FillEvent) and fill.quantity == Decimal("0.4")
    assert isinstance(warn, LogEvent) and "'PAUSED'" in warn.message and warn.level == "warning"
    # the order's state is kept
    assert decode_execution_report(paused, 1, logged, quote_currency="BTC") == [fill]
    assert decode_execution_report(dict(reports["new"], X="PAUSED"), 1, logged) == []


KEY = "k" * 64
SECRET = "s3cr3t" + "x" * 58


def connected_broker(monkeypatch, stream_messages: list[Any], requests: list[dict[str, Any]]):
    monkeypatch.setenv("BINANCE_TESTNET_API_KEY", KEY)
    monkeypatch.setenv("BINANCE_TESTNET_API_SECRET", SECRET)
    server_ms = int(time.time() * 1000) + 1500

    def get_json(url: str, **kwargs: Any) -> Any:
        if url.endswith("/api/v3/time"):
            return {"serverTime": server_ms}
        if url.endswith("/api/v3/ticker/price"):
            return [{"symbol": "BTCUSDT", "price": "60000.00"}]
        raise AssertionError(url)

    sent: list[dict[str, Any]] = []

    class Socket:
        async def send(self, text: str) -> None:
            sent.append(json.loads(text))

    async def stream(url, subscribe=(), *, decode=None, on_connect=None, **kwargs):
        await on_connect(Socket())
        yield wire({"id": sent[0]["id"], "status": 200, "result": {"subscriptionId": 0}})
        for message in stream_messages:
            yield wire(message)
        await asyncio.Event().wait()

    monkeypatch.setattr(_http, "get_json", get_json)
    monkeypatch.setattr("vietquant.adapters._ws.stream_messages", stream)
    outcomes: list[Any] = []

    def fake_request(method: str, url: str, *, params=None, headers=None, **kwargs: Any) -> bytes:
        requests.append(
            {"method": method, "url": url, "params": dict(params or {}), "headers": headers}
        )
        outcome = outcomes.pop(0) if outcomes else b"{}"
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(_http, "request", fake_request)
    return sent, outcomes


def test_broker_requires_credentials_by_name(monkeypatch) -> None:
    monkeypatch.delenv("BINANCE_TESTNET_API_KEY", raising=False)
    monkeypatch.delenv("BINANCE_TESTNET_API_SECRET", raising=False)
    with pytest.raises(MissingCredentials, match="BINANCE_TESTNET_API_KEY"):
        asyncio.run(BinanceTestnetBroker().connect())
    monkeypatch.setenv("BINANCE_TESTNET_API_KEY", KEY)
    with pytest.raises(MissingCredentials, match="BINANCE_TESTNET_API_SECRET"):
        asyncio.run(BinanceTestnetBroker().connect())
    with pytest.raises(AdapterError, match="connect"):
        asyncio.run(BinanceTestnetBroker().submit(request()))


def test_broker_subscribes_signed_and_streams_order_events(monkeypatch) -> None:
    reports = fixture("binance_execution_reports.json")
    sent: list[dict[str, Any]] = []

    async def main() -> list[Any]:
        nonlocal sent
        sent, _ = connected_broker(
            monkeypatch, [reports["new"], reports["partial_fill"], reports["canceled"]], []
        )
        broker = BinanceTestnetBroker(quote_currency="BTC")  # the fixture trades ETHBTC
        await broker.connect()
        assert 1000 < broker._offset_ms < 2000  # clock offset to the server measured at connect
        events = broker.events()
        got = [await asyncio.wait_for(anext(events), 2) for _ in range(4)]
        await broker.close()
        assert [e async for e in events] == []  # closed: the iterator ends
        return got

    got = asyncio.run(main())
    request_sent = sent[0]
    assert request_sent["method"] == "userDataStream.subscribe.signature"
    params = request_sent["params"]
    assert params["apiKey"] == KEY
    assert params["signature"] == sign(SECRET, f"apiKey={KEY}&timestamp={params['timestamp']}")
    assert [type(e).__name__ for e in got] == [
        "OrderEvent",
        "FillEvent",
        "OrderEvent",
        "OrderEvent",
    ]
    assert [getattr(e, "state", None) for e in got if isinstance(e, OrderEvent)] == [
        OrderState.ACCEPTED,
        OrderState.PARTIALLY_FILLED,
        OrderState.CANCELED,
    ]
    assert SECRET not in json.dumps([e.to_dict() for e in got])


def test_broker_signed_requests_and_error_handling(monkeypatch) -> None:
    requests: list[dict[str, Any]] = []

    async def main() -> list[Any]:
        _, outcomes = connected_broker(monkeypatch, [], requests)
        broker = BinanceTestnetBroker()
        await broker.connect()
        events = broker.events()

        await broker.submit(request())
        outcomes.append(
            AdapterError(
                "POST https://testnet.binance.vision/api/v3/order failed with HTTP 400: "
                '{"code":-2010,"msg":"Account has insufficient balance for requested action."}'
            )
        )
        await broker.submit(request(client_order_id="vq-2"))  # refused -> REJECTED event
        rejected = await asyncio.wait_for(anext(events), 2)

        outcomes.append(
            AdapterError(
                "POST https://x/api/v3/order failed with HTTP 401: "
                '{"code":-2015,"msg":"Invalid API-key, IP, or permissions"}'
            )
        )
        with pytest.raises(AdapterError, match="-2015.*testnet keys"):
            await broker.submit(request(client_order_id="vq-3"))
        outcomes.append(AdapterError("POST https://x/api/v3/order failed with HTTP 429: {}"))
        with pytest.raises(AdapterError, match="rate limit"):
            await broker.submit(request(client_order_id="vq-4"))
        outcomes.append(_http.TransportError("POST https://x/api/v3/order failed: timed out"))
        with pytest.raises(UnknownOutcome, match="UNKNOWN.*timed out"):
            await broker.submit(request(client_order_id="vq-5"))

        with pytest.raises(AdapterError, match="unknown order"):
            await broker.cancel("never-sent")
        await broker.cancel("vq-1")
        await broker.close()
        return [rejected]

    (rejected,) = asyncio.run(main())
    assert isinstance(rejected, OrderEvent) and rejected.state is OrderState.REJECTED
    assert rejected.client_order_id == "vq-2" and rejected.reason.startswith("-2010: Account has")

    first = requests[0]
    assert first["method"] == "POST" and first["url"].endswith("/api/v3/order")
    assert first["headers"] == {"X-MBX-APIKEY": KEY}
    params = dict(first["params"])
    signature = params.pop("signature")
    assert list(first["params"])[-1] == "signature"  # signature is the last parameter
    assert signature == sign(SECRET, "&".join(f"{k}={v}" for k, v in params.items()))
    assert {"timestamp", "recvWindow", "newClientOrderId"} <= params.keys()
    assert SECRET not in json.dumps(requests)
    cancel = requests[-1]
    assert cancel["method"] == "DELETE"
    assert (
        cancel["params"]["origClientOrderId"] == "vq-1" and cancel["params"]["symbol"] == "BTCUSDT"
    )


def _spot_order_row(client_order_id: str, status: str = "NEW") -> bytes:
    return json.dumps(
        {
            "symbol": "BTCUSDT",
            "orderId": 4711,
            "clientOrderId": client_order_id,
            "price": "60000.10",
            "origQty": "0.5",
            "executedQty": "0.0",
            "status": status,
            "type": "LIMIT",
            "side": "BUY",
            "updateTime": 1_700_000_000_000,
        }
    ).encode()


_NO_SUCH_ORDER = AdapterError(
    "GET https://testnet.binance.vision/api/v3/order failed with HTTP 400: "
    '{"code":-2013,"msg":"Order does not exist."}'
)


def _submit_through_venue(monkeypatch, outcomes_after_connect: list[Any], cid: str = "vq-9"):
    """Run one submit through ``BrokerVenue`` over the spot broker; returns (events, requests)."""
    from vietquant.runtime.clock import LiveClock
    from vietquant.runtime.venues import BrokerVenue

    requests: list[dict[str, Any]] = []
    events: list[Any] = []

    async def main() -> None:
        _, outcomes = connected_broker(monkeypatch, [], requests)
        outcomes.extend(outcomes_after_connect)
        venue = BrokerVenue(BinanceTestnetBroker(), name="spot", unknown_outcome_delays=(0, 0))
        venue.connect(events.append, LiveClock(), None)  # type: ignore[arg-type]
        await venue.start()
        venue.submit(request(client_order_id=cid))
        for _ in range(200):
            await asyncio.sleep(0.01)
            if any(
                isinstance(e, OrderEvent)
                or (isinstance(e, LogEvent) and e.data.get("state") == "submit_unresolved")
                for e in events
            ):
                break
        await venue.stop()

    asyncio.run(main())
    return [e for e in events if isinstance(e, OrderEvent)], requests


def test_a_spot_submit_timeout_resolves_to_accepted_when_the_venue_has_the_order(
    monkeypatch,
) -> None:
    timeout = _http.TransportError("POST https://x/api/v3/order failed: timed out")
    orders, requests = _submit_through_venue(monkeypatch, [timeout, _spot_order_row("vq-9")])
    assert [(o.client_order_id, o.state) for o in orders] == [("vq-9", OrderState.ACCEPTED)]
    assert orders[0].venue_order_id == "4711" and orders[0].quantity == Decimal("0.5")
    query = requests[-1]
    assert query["method"] == "GET" and query["url"].endswith("/api/v3/order")
    params = dict(query["params"])
    signature = params.pop("signature")
    assert params["origClientOrderId"] == "vq-9" and params["symbol"] == "BTCUSDT"
    assert signature == sign(SECRET, "&".join(f"{k}={v}" for k, v in params.items()))
    assert query["headers"] == {"X-MBX-APIKEY": KEY}


@pytest.mark.parametrize(
    "timeout",
    [
        _http.TransportError("POST https://x/api/v3/order failed: timed out"),
        AdapterError('POST https://x/api/v3/order failed with HTTP 400: {"code":-1007}'),
    ],
)
def test_spot_submit_is_not_rejected_by_empty_status_queries(monkeypatch, timeout) -> None:
    orders, requests = _submit_through_venue(monkeypatch, [timeout, _NO_SUCH_ORDER, _NO_SUCH_ORDER])
    assert orders == []
    assert [r["method"] for r in requests if r["url"].endswith("/api/v3/order")] == [
        "POST",
        "GET",
        "GET",
    ]


def test_a_spot_http_5xx_is_unknown_but_a_4xx_refusal_stays_rejected(monkeypatch) -> None:
    refusal = AdapterError(
        "POST https://x/api/v3/order failed with HTTP 400: "
        '{"code":-2010,"msg":"Account has insufficient balance for requested action."}'
    )
    orders, requests = _submit_through_venue(monkeypatch, [refusal])
    assert [o.state for o in orders] == [OrderState.REJECTED]
    assert orders[0].reason.startswith("-2010:") and orders[0].reason_code == ""  # a failure
    assert not any(r["method"] == "GET" for r in requests)  # no status query for a refusal

    async def main() -> None:
        connected_broker(monkeypatch, [], [])
        broker = BinanceTestnetBroker()
        await broker.connect()
        monkeypatch.setattr(
            _http,
            "request",
            lambda *a, **k: (_ for _ in ()).throw(
                _http.TransportError("POST https://x/api/v3/order failed with HTTP 503: {}")
            ),
        )
        with pytest.raises(UnknownOutcome):
            await broker.submit(request())
        await broker.close()

    asyncio.run(main())


def test_an_unreadable_success_reply_to_a_spot_submit_leaves_the_order_unresolved(
    monkeypatch,
) -> None:
    # HTTP 200 whose body is not JSON: the order may be live, so it is queried, never refused
    gateway = b"<html>gateway</html>"
    orders, requests = _submit_through_venue(monkeypatch, [gateway, _NO_SUCH_ORDER, _NO_SUCH_ORDER])
    assert orders == []
    assert [r["method"] for r in requests if r["url"].endswith("/api/v3/order")] == [
        "POST",
        "GET",
        "GET",
    ]


def test_a_restored_spot_order_is_cancelled_with_its_own_symbol_and_id(
    monkeypatch, tmp_path
) -> None:
    from vietquant.runtime.clock import LiveClock
    from vietquant.runtime.orderjournal import OrderJournal
    from vietquant.runtime.venues import BrokerVenue

    path = tmp_path / "spot.orders.jsonl"
    journal = OrderJournal.open(path)  # what an earlier run left: OLD-1 working on ETHUSDT
    journal.submit(request(client_order_id="OLD-1", instrument="BINANCE:ETHUSDT"), 1)
    journal.sent("OLD-1")
    journal.close()
    requests: list[dict[str, Any]] = []
    events: list[Any] = []

    async def main() -> None:
        connected_broker(monkeypatch, [], requests)
        venue = BrokerVenue(BinanceTestnetBroker(), name="spot", journal=OrderJournal.load(path))
        venue.connect(events.append, LiveClock(), None)  # type: ignore[arg-type]
        await venue.start()
        venue.cancel("OLD-1")
        await venue.stop()  # waits for the cancel

    asyncio.run(main())
    (cancel,) = [r for r in requests if r["method"] == "DELETE"]
    assert cancel["url"].endswith("/api/v3/order")
    assert cancel["params"]["symbol"] == "ETHUSDT"
    assert cancel["params"]["origClientOrderId"] == "OLD-1"
    assert not [e for e in events if isinstance(e, LogEvent) and e.level == "error"]


def test_broker_account_and_positions(monkeypatch) -> None:
    requests: list[dict[str, Any]] = []
    payload = {
        "updateTime": 1672515782136,
        "balances": [
            {"asset": "USDT", "free": "900.50", "locked": "100.00"},
            {"asset": "BTC", "free": "0.10", "locked": "0.05"},
            {"asset": "XYZ", "free": "0.00", "locked": "0.00"},
        ],
    }

    async def main() -> tuple[Any, Any]:
        _, outcomes = connected_broker(monkeypatch, [], requests)
        broker = BinanceTestnetBroker()
        await broker.connect()
        outcomes.extend([json.dumps(payload).encode(), json.dumps(payload).encode()])
        account = await broker.account()
        positions = await broker.positions()
        await broker.close()
        return account, positions

    account, positions = asyncio.run(main())
    assert account.currency == "USDT" and account.cash == Decimal("1000.50")
    assert account.buying_power == Decimal("900.50")
    assert account.equity == Decimal("1000.50") + Decimal("0.15") * Decimal(60000)
    assert len(positions) == 1 and positions[0].instrument == "BINANCE:BTCUSDT"
    assert positions[0].quantity == Decimal("0.15") and positions[0].settled == Decimal("0.10")


# ===================================================================================== Coinbase
def fake_coinbase_candles(calls: list[dict[str, Any]], missing: set[int] = frozenset()):  # type: ignore[assignment]
    def parse(text: str) -> int:
        return int(datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC).timestamp())

    def get_json(url: str, *, params: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        assert url.endswith("/products/BTC-USD/candles") and params is not None
        calls.append(dict(params))
        g = params["granularity"]
        lo, hi = parse(params["start"]), parse(params["end"])
        opens = [t for t in range(-(-lo // g) * g, hi + 1, g) if t not in missing]
        assert len(opens) <= 300, "exchange rejects more than 300 candles"
        return [
            [t, t % 1000, t % 1000 + 2, t % 1000 + 1, t % 1000 + 1, 1.5] for t in reversed(opens)
        ]

    return get_json


def test_coinbase_bars_windows_tile_exactly_even_for_unaligned_start(monkeypatch) -> None:
    start = T0 + timedelta(seconds=30)  # not on the minute grid
    end = start + timedelta(minutes=1000)
    gap_open = int((T0 + timedelta(minutes=600)).timestamp())  # a bucket without trades
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(_http, "get_json", fake_coinbase_candles(calls, {gap_open}))
    table = CoinbaseData(requests_per_second=1000).bars("BTC-USD", "1m", start, end)
    ts = table["ts"]
    assert len(calls) == 4 and len(table) == 999  # 1000 closes minus the empty bucket
    gaps = [(a, b) for a, b in zip(ts, ts[1:], strict=False) if b - a != timedelta(minutes=1)]
    assert gaps == [(T0 + timedelta(minutes=600), T0 + timedelta(minutes=602))]  # no seam losses
    assert ts[0] == T0 + timedelta(minutes=1) and ts[-1] == T0 + timedelta(minutes=1000)
    # columns follow [time, low, high, open, close, volume]
    first_open = int(ts[0].timestamp()) - 60
    assert table["low"][0] == first_open % 1000 and table["high"][0] == first_open % 1000 + 2
    assert table["open"][0] == first_open % 1000 + 1 and table["volume"][0] == 1.5


def test_coinbase_bars_daily_and_validation(monkeypatch) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(_http, "get_json", fake_coinbase_candles(calls))
    table = CoinbaseData(requests_per_second=1000).bars(
        "BTC/USD", "1d", T0, T0 + timedelta(days=700)
    )
    assert len(table) == 701 and len(calls) == 3  # 300-candle windows
    with pytest.raises(ValueError, match="does not support"):
        CoinbaseData().bars("BTC-USD", "2h", T0, T0 + timedelta(days=1))
    with pytest.raises(ValueError, match="product id"):
        CoinbaseData().bars("BTCUSD", "1m", T0, T0 + timedelta(days=1))
    monkeypatch.setattr(_http, "get_json", lambda *a, **k: {"message": "NotFound"})
    with pytest.raises(AdapterError, match="expected a list"):
        CoinbaseData().bars("BTC-USD", "1m", T0, T0 + timedelta(hours=1))


def test_coinbase_symbol_info(monkeypatch) -> None:
    monkeypatch.setattr(_http, "get_json", lambda url, **kw: fixture("coinbase_product.json"))
    data = CoinbaseData()
    info = data.symbol_info("BTC-USD")
    assert info["tick_size"] == Decimal("0.01") and info["lot_size"] == Decimal("1E-8")
    assert info["min_notional"] == Decimal(1)
    assert data.rules("BTC-USD").lot_size == Decimal("1E-8")


def test_coinbase_feed_maps_matches_and_books() -> None:
    msgs = fixture("coinbase_ws.json")
    feed = CoinbaseBookFeed(["trades", "quotes", "book"])
    (sell_maker,), _ = feed.feed(msgs["match_sell_maker"], 1)
    (buy_maker,), _ = feed.feed(msgs["match_buy_maker"], 1)
    assert sell_maker.aggressor is Side.BUY and buy_maker.aggressor is Side.SELL  # side = maker
    assert sell_maker.ts_event == iso_to_ns("2014-11-07T08:19:27.028459Z")
    assert sell_maker.trade_id == "10" and sell_maker.instrument == "COINBASE:BTC-USD"

    assert feed.feed(msgs["update_new_best_bid"], 1) == ([], False)  # before any snapshot
    events, resync = feed.feed(msgs["snapshot"], 2)
    assert not resync and [e.kind for e in events] == ["book", "quote"]
    snap, quote = events
    assert [level.price for level in snap.asks] == [Decimal("10102.55"), Decimal(10103)]
    assert (quote.bid, quote.ask, quote.bid_size) == (
        Decimal("10101.10"),
        Decimal("10102.55"),
        Decimal("0.45054140"),
    )

    events, _ = feed.feed(msgs["update_new_best_bid"], 3)
    assert [e.kind for e in events] == ["book_delta", "quote"]
    assert events[0].side is Side.BUY and events[0].sequence == 2
    assert events[1].bid == Decimal("10101.80")
    events, _ = feed.feed(msgs["update_deep_level"], 4)
    assert [e.kind for e in events] == ["book_delta"]  # top unchanged: no quote
    assert feed.feed(msgs["heartbeat"], 4) == ([], False)

    events, resync = feed.feed(msgs["update_crossed"], 5)
    assert resync and events == []  # crossed book: caller must resync, nothing emitted
    with pytest.raises(AdapterError, match="authentication"):
        feed.feed(msgs["error"], 5)


def test_coinbase_feed_respects_requested_channels() -> None:
    msgs = fixture("coinbase_ws.json")
    quotes_only = CoinbaseBookFeed(["quotes"])
    assert quotes_only.feed(msgs["match_sell_maker"], 1) == ([], False)
    events, _ = quotes_only.feed(msgs["snapshot"], 1)
    assert [e.kind for e in events] == ["quote"]
    events, _ = quotes_only.feed(msgs["update_deep_level"], 1)
    assert events == []  # book not requested, top unchanged


def test_coinbase_stream_reconnects_when_book_is_crossed(monkeypatch) -> None:
    msgs = fixture("coinbase_ws.json")
    closed: list[bool] = []

    class Socket:
        async def close(self) -> None:
            closed.append(True)

    ws = Socket()
    urls: list[Any] = []
    script = [
        msgs["snapshot"],
        msgs["update_new_best_bid"],
        msgs["update_crossed"],
        RECONNECTED,
        msgs["snapshot"],
    ]
    monkeypatch.setattr("vietquant.adapters._ws.stream_messages", fake_stream(script, ws, urls))
    events = collect(CoinbaseData().stream(["BTC-USD"], ["quotes", "book"]))
    assert [e.kind for e in events] == [
        "book",
        "quote",
        "book_delta",
        "quote",
        "log",  # crossed: resync requested
        "log",  # reconnected
        "book",
        "quote",
    ]
    assert closed == [True]
    logs = [e for e in events if isinstance(e, LogEvent)]
    assert "crossed" in logs[0].message and "reconnected" in logs[1].message
    assert urls[0][1] == [
        {"type": "subscribe", "product_ids": ["BTC-USD"], "channels": ["level2_50"]}
    ]
    with pytest.raises(AdapterError, match="support"):
        CoinbaseData().stream(["BTC-USD"], ["ticker"])


def test_coinbase_bar_event_from_candle_row() -> None:
    bar = bar_event("BTC-USD", "1m", [1704067200, "99.5", "101", "100", "100.5", "7.25"], 60, 9)
    assert bar.ts_event == 1704067260 * 1_000_000_000  # open + interval = bar close
    assert (bar.open, bar.high, bar.low, bar.close, bar.volume) == (
        Decimal(100),
        Decimal(101),
        Decimal("99.5"),
        Decimal("100.5"),
        Decimal("7.25"),
    )


# ======================================================================================= Kraken
def fake_kraken_ohlc(now_minute: int, calls: list[dict[str, Any]]):
    series = [
        [m * 60, "1", "2", "0.5", "1.5", "1.2", "3.0", 4]
        for m in range(now_minute - 2000, now_minute + 1)
    ]

    def get_json(url: str, *, params: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        assert url.endswith("/0/public/OHLC") and params is not None
        calls.append(dict(params))
        pool = series[-720:]  # Kraken only ever serves the latest 720 candles
        page = [row for row in pool if row[0] > params["since"]]
        return {"error": [], "result": {"XXBTZUSD": page, "last": pool[-1][0]}}

    return get_json


def test_kraken_bars_drop_forming_candle_and_report_limited_history(monkeypatch) -> None:
    now = datetime.now(UTC)
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(_http, "get_json", fake_kraken_ohlc(int(now.timestamp() // 60), calls))
    data = KrakenData(requests_per_second=1000)
    table = data.bars("XBT/USD", "1m", now - timedelta(hours=10), now)
    assert 598 <= len(table) <= 601 and max(table["ts"]) <= now  # newest candle is forming
    assert table["symbol"][0] == "BTC/USD" and calls[0]["pair"] == "BTC/USD"
    assert table["volume"][0] == 3.0 and table["open"][0] == 1.0

    with pytest.raises(AdapterError, match="latest 720 1m candles"):
        data.bars("XBT/USD", "1m", now - timedelta(hours=20), now)
    partial = data.bars("XBT/USD", "1m", now - timedelta(hours=20), now, allow_partial=True)
    assert 700 <= len(partial) <= 720
    with pytest.raises(ValueError, match="does not support"):
        data.bars("XBT/USD", "2m", now - timedelta(hours=1), now)
    with pytest.raises(ValueError, match="BASE/QUOTE"):
        data.bars("XBTUSD", "1m", now - timedelta(hours=1), now)


def test_kraken_error_payloads_are_reported(monkeypatch) -> None:
    monkeypatch.setattr(
        _http, "get_json", lambda *a, **k: {"error": ["EQuery:Unknown asset pair"], "result": {}}
    )
    with pytest.raises(AdapterError, match="Unknown asset pair"):
        KrakenData().bars("XBT/USD", "1m", T0, T0 + timedelta(hours=1))


def test_kraken_symbol_info_and_rules(monkeypatch) -> None:
    monkeypatch.setattr(_http, "get_json", lambda url, **kw: fixture("kraken_asset_pairs.json"))
    data = KrakenData()
    info = data.symbol_info("XBT/USD")
    assert info["tick_size"] == Decimal("0.1") and info["lot_size"] == Decimal("1E-8")
    assert (info["price_decimals"], info["qty_decimals"]) == (1, 8)
    assert data.rules("XBT/USD").id == "crypto.spot.btcusd"


def test_kraken_checksum_matches_the_documented_string_construction() -> None:
    book = LocalBook()
    book.set_level(Side.SELL, Decimal("0.5"), Decimal("10"))
    book.set_level(Side.BUY, Decimal("0.4"), Decimal("20"))
    # asks first, then bids; price then qty; decimal point and leading zeros removed
    assert book_checksum(book, 1, 1) == zlib.crc32(b"51004200") == 2725891050
    book.set_level(Side.SELL, Decimal("0.6"), Decimal("0.05"))
    assert book_checksum(book, 1, 2) == zlib.crc32(b"510006542000")


def kraken_levels(pairs: list[tuple[str, str]]) -> list[dict[str, Any]]:
    return [{"price": Decimal(p), "qty": Decimal(q)} for p, q in pairs]


def manual_checksum(asks: dict[str, str], bids: dict[str, str], pp: int, qp: int) -> int:
    def digits(value: str, places: int) -> str:
        return f"{Decimal(value):.{places}f}".replace(".", "").lstrip("0")

    parts = [digits(p, pp) + digits(asks[p], qp) for p in sorted(asks, key=Decimal)[:10]]
    parts += [
        digits(p, pp) + digits(bids[p], qp) for p in sorted(bids, key=Decimal, reverse=True)[:10]
    ]
    return zlib.crc32("".join(parts).encode())


def book_message(kind: str, bids, asks, checksum: int) -> dict[str, Any]:
    return {
        "channel": "book",
        "type": kind,
        "data": [
            {
                "symbol": "BTC/USD",
                "bids": [{"price": p, "qty": q} for p, q in bids],
                "asks": [{"price": p, "qty": q} for p, q in asks],
                "checksum": checksum,
                "timestamp": "2026-11-20T03:05:45.991390Z",
            }
        ],
    }


def test_kraken_feed_applies_book_updates_verifies_checksum_and_trims_depth() -> None:
    feed = KrakenFeed(["book"], depth=2, precisions={"BTC/USD": (1, 1)})
    bids = {"100.0": "1.0", "99.5": "2.0"}
    asks = {"100.5": "1.5", "101.0": "3.0"}
    snap = book_message("snapshot", bids.items(), asks.items(), manual_checksum(asks, bids, 1, 1))
    (snapshot,), resync = feed.feed(wire(snap), 1)
    assert not resync and isinstance(snapshot, BookSnapshot) and snapshot.sequence == 1
    assert [level.price for level in snapshot.bids] == [Decimal("100.0"), Decimal("99.5")]

    # a better bid arrives: 99.5 falls out of the subscribed depth and is removed explicitly
    new_bids = {"100.0": "1.0", "99.8": "1.0"}
    update = book_message("update", [("99.8", "1.0")], [("101.0", "0")], 0)
    expected_asks = {"100.5": "1.5"}
    update["data"][0]["checksum"] = manual_checksum(expected_asks, new_bids, 1, 1)
    events, resync = feed.feed(wire(update), 2)
    assert not resync
    assert [(e.side, e.price, e.size) for e in events] == [
        (Side.BUY, Decimal("99.8"), Decimal("1.0")),
        (Side.SELL, Decimal("101.0"), Decimal(0)),
        (Side.BUY, Decimal("99.5"), Decimal(0)),
    ]
    assert all(e.sequence == 2 for e in events)

    bad = book_message("update", [("99.9", "1.0")], [], 12345)  # wrong checksum
    events, resync = feed.feed(wire(bad), 3)
    assert resync and events == []
    later = book_message("update", [("99.7", "1.0")], [], 0)
    assert feed.feed(wire(later), 4) == ([], False)  # ignored until a fresh snapshot arrives


def test_kraken_feed_needs_precisions_for_checksums() -> None:
    feed = KrakenFeed(["book"], depth=10)
    msg = book_message("snapshot", [("1.0", "1.0")], [("2.0", "1.0")], 1)
    with pytest.raises(AdapterError, match="decimals"):
        feed.feed(wire(msg), 1)


def test_kraken_feed_trade_ticker_status_and_errors() -> None:
    msgs = fixture("kraken_ws.json")
    feed = KrakenFeed(["trades", "quotes"])
    (trade,), _ = feed.feed(msgs["trade"], 5)
    assert isinstance(trade, TradeTick) and trade.aggressor is Side.BUY  # side is the taker's
    assert trade.instrument == "KRAKEN:BTC/USD" and trade.trade_id == "116928437"
    assert trade.ts_event == iso_to_ns("2026-11-20T03:05:45.991390Z")
    assert trade.price == Decimal("61961.4") and trade.size == Decimal("0.0004448")
    (quote,), _ = feed.feed(msgs["ticker"], 5)
    assert isinstance(quote, QuoteTick) and quote.bid == Decimal("61961.3")
    assert quote.ask_size == Decimal("0.99961006")
    (status,), _ = feed.feed(msgs["status_degraded"], 5)
    assert isinstance(status, LogEvent) and status.data["system"] == "cancel_only"
    assert feed.feed(msgs["heartbeat"], 5) == ([], False)
    with pytest.raises(AdapterError, match="Currency pair not supported"):
        feed.feed(msgs["subscribe_failure"], 5)


def ohlc(begin: str, close: str, kind: str = "update") -> dict[str, Any]:
    def candle(start: str, last: str) -> dict[str, Any]:
        return {
            "symbol": "BTC/USD",
            "open": "100.0",
            "high": "110.0",
            "low": "90.0",
            "close": last,
            "trades": 5,
            "volume": "2.5",
            "vwap": "101.0",
            "interval_begin": f"2026-11-20T{start}:00.000000000Z",
            "interval": 1,
        }

    return {"channel": "ohlc", "type": kind, "data": [candle(begin, close)]}


def test_kraken_ohlc_emits_a_bar_only_when_the_next_candle_starts() -> None:
    feed = KrakenFeed(["bars"])
    history = {
        "channel": "ohlc",
        "type": "snapshot",
        "data": ohlc("03:00", "1.0")["data"] + ohlc("03:01", "2.0")["data"],
    }
    assert feed.feed(wire(history), 1) == ([], False)  # history is not replayed as bars
    assert feed.feed(wire(ohlc("03:01", "3.0")), 1) == ([], False)  # still forming
    (bar,), _ = feed.feed(wire(ohlc("03:02", "4.0")), 2)
    assert isinstance(bar, BarEvent) and bar.interval == "1m"
    assert bar.close == Decimal("3.0")  # the last values seen for the candle that just ended
    assert bar.ts_event == iso_to_ns("2026-11-20T03:02:00Z")  # bar close = next candle's start
    assert feed.feed(wire(ohlc("03:01", "9.9")), 2) == ([], False)  # late stale update: ignored
    # after a reconnect the snapshot repairs the gap: the held candle's final values arrive
    reconnect = {
        "channel": "ohlc",
        "type": "snapshot",
        "data": ohlc("03:02", "5.0")["data"] + ohlc("03:03", "6.0")["data"],
    }
    (fixed,), _ = feed.feed(wire(reconnect), 3)
    assert fixed.ts_event == iso_to_ns("2026-11-20T03:03:00Z") and fixed.close == Decimal("5.0")
    assert KrakenFeed(["trades"]).feed(wire(ohlc("03:02", "1")), 1) == ([], False)


def test_kraken_stream_subscribes_and_resyncs_on_checksum_mismatch(monkeypatch) -> None:
    bids, asks = {"100.0": "1.0"}, {"101.0": "1.0"}
    good = book_message("snapshot", bids.items(), asks.items(), manual_checksum(asks, bids, 1, 1))
    corrupt = book_message("update", [("99.0", "1.0")], [], 1)
    closed: list[bool] = []

    class Socket:
        async def close(self) -> None:
            closed.append(True)

    urls: list[Any] = []
    script = [good, corrupt, RECONNECTED, good]
    monkeypatch.setattr(
        "vietquant.adapters._ws.stream_messages", fake_stream(script, Socket(), urls)
    )
    data = KrakenData()
    monkeypatch.setattr(data, "symbol_info", lambda pair: {"price_decimals": 1, "qty_decimals": 1})
    events = collect(data.stream(["XBT/USD"], ["book", "trades"]))
    assert [e.kind for e in events] == ["book", "log", "log", "book"]
    assert "checksum" in events[1].message and "reconnected" in events[2].message
    assert closed == [True]
    channels = [s["params"]["channel"] for s in urls[0][1]]
    assert channels == ["book", "trade"]
    assert urls[0][1][0]["params"] == {"channel": "book", "depth": 10, "symbol": ["BTC/USD"]}
    with pytest.raises(ValueError, match="book_depth"):
        KrakenData(book_depth=7)


# ========================================================================================= CCXT
def install_fake_ccxt(monkeypatch, exchange_cls: type) -> None:
    module = types.ModuleType("ccxt")
    module.exchanges = ["fakex"]  # type: ignore[attr-defined]
    module.fakex = exchange_cls  # type: ignore[attr-defined]
    module.BaseError = FakeBaseError  # type: ignore[attr-defined]
    module.TICK_SIZE = 4  # type: ignore[attr-defined]
    module.DECIMAL_PLACES = 2  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ccxt", module)


class FakeBaseError(Exception):
    pass


class FakeExchange:
    timeframes = {"1m": "1m", "1h": "1h"}
    precisionMode = 4
    ohlcv_calls: list[Any] = []

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.trade_batches: list[list[dict[str, Any]]] = []

    def fetch_ohlcv(self, symbol, timeframe, since=None, limit=None):
        step = 60_000
        type(self).ohlcv_calls.append((symbol, timeframe, since, limit))
        if symbol == "BAD/USD":
            raise FakeBaseError("symbol not found")
        now_ms = int(time.time() * 1000)
        first = -(-(since or now_ms - 10 * step) // step) * step
        rows = []
        for open_ms in range(first, now_ms + 1, step):
            if len(rows) >= 500:  # smaller than the usual 1000: pagination must continue
                break
            rows.append([open_ms, 1.5, 2.5, 0.5, 2.0, open_ms // step])
        return rows

    def load_markets(self):
        return {}

    def market(self, symbol):
        return {
            "symbol": symbol,
            "base": "BTC",
            "quote": "USDT",
            "active": True,
            "precision": {"price": 0.01, "amount": 0.0001},
            "limits": {"amount": {"min": 0.0001}, "cost": {"min": 5}},
        }

    def fetch_trades(self, symbol, since=None, limit=None):
        return self.trade_batches.pop(0) if self.trade_batches else []

    def close(self):
        return None


def test_ccxt_missing_extra_names_the_providers_extra(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "ccxt", None)  # makes `import ccxt` raise ImportError
    data = CcxtData("binance")
    with pytest.raises(AdapterError, match=r"providers extra.*vietquant\[providers\]"):
        data.bars("BTC/USDT", "1m", T0, T0 + timedelta(hours=1))
    with pytest.raises(AdapterError, match="providers extra"):
        data.stream(["BTC/USDT"], ["trades"])


def test_ccxt_argument_and_exchange_validation(monkeypatch) -> None:
    install_fake_ccxt(monkeypatch, FakeExchange)
    for kwargs in (
        {"poll_interval": 0},
        {"page_limit": 0},
        {"bar_interval": "x"},
        {"book_depth": 0},
    ):
        with pytest.raises(ValueError):
            CcxtData("fakex", **kwargs)
    with pytest.raises(ValueError, match="not a CCXT exchange id"):
        CcxtData("nope").bars("BTC/USDT", "1m", T0, T0 + timedelta(hours=1))
    with pytest.raises(ValueError, match="does not support interval"):
        CcxtData("fakex").bars("BTC/USDT", "5m", T0, T0 + timedelta(hours=1))
    with pytest.raises(AdapterError, match="symbol not found"):
        CcxtData("fakex").bars("BAD/USD", "1m", T0, T0 + timedelta(hours=1))


def test_ccxt_bars_paginate_beyond_one_page_and_keep_closed_bars_only(monkeypatch) -> None:
    install_fake_ccxt(monkeypatch, FakeExchange)
    FakeExchange.ohlcv_calls.clear()
    data = CcxtData("fakex")
    start, end = T0, T0 + timedelta(minutes=1200)
    table = data.bars("BTC/USDT", "1m", start, end)
    assert len(table) == 1201 and table["ts"][0] == start and table["ts"][-1] == end
    assert all(
        b - a == timedelta(minutes=1) for a, b in zip(table["ts"], table["ts"][1:], strict=False)
    )
    assert len(FakeExchange.ohlcv_calls) >= 3  # 500 rows per page
    now = datetime.now(UTC)
    recent = data.bars("BTC/USDT", "1m", now - timedelta(minutes=20), now + timedelta(hours=1))
    assert max(recent["ts"]) <= now and len(recent) >= 18


def test_ccxt_symbol_info_and_rules(monkeypatch) -> None:
    install_fake_ccxt(monkeypatch, FakeExchange)
    data = CcxtData("fakex")
    info = data.symbol_info("BTC/USDT")
    assert info["tick_size"] == Decimal("0.01") and info["lot_size"] == Decimal("0.0001")
    assert info["min_notional"] == Decimal(5)
    assert data.rules("BTC/USDT").id == "crypto.spot.btcusdt"
    FakeExchange.precisionMode = 3
    try:
        with pytest.raises(AdapterError, match="significant-digits"):
            data.symbol_info("BTC/USDT")
    finally:
        FakeExchange.precisionMode = 4


def test_ccxt_trade_polling_deduplicates_and_skips_history(monkeypatch) -> None:
    install_fake_ccxt(monkeypatch, FakeExchange)
    data = CcxtData("fakex", poll_interval=0.01)
    base = int(time.time() * 1000) + 5_000  # after the stream's start
    old = {"id": "0", "timestamp": base - 60_000, "price": 1, "amount": 1, "side": "buy"}
    t1 = {"id": "1", "timestamp": base, "price": 100.5, "amount": 0.25, "side": "sell"}
    t2 = {"id": "2", "timestamp": base + 1, "price": 100.75, "amount": 1, "side": None}
    data._client().trade_batches = [[old, t1], [t1, t2], [t1, t2]]

    async def run() -> list[Any]:
        stream = data.stream(["BTC/USDT"], ["trades"])
        out = []
        async for event in stream:
            out.append(event)
            if len(out) == 2:
                break
        await stream.aclose()
        await data.close()
        return out

    first, second = asyncio.run(run())
    assert (first.trade_id, first.aggressor, first.price) == ("1", Side.SELL, Decimal("100.5"))
    assert second.trade_id == "2" and second.aggressor is None
    assert first.instrument == "FAKEX:BTC/USDT"


# ======================================================================================== live
@LIVE
@pytest.mark.parametrize(
    ("factory", "symbol", "lot"),
    [
        (BinanceData, "BTCUSDT", "0.00001"),
        (CoinbaseData, "BTC-USD", "0.00000001"),
        (KrakenData, "XBT/USD", "0.00000001"),
    ],
)
def test_live_history_and_symbol_info(factory, symbol, lot) -> None:
    data = factory()
    now = datetime.now(UTC)
    minutes = data.bars(symbol, "1m", now - timedelta(hours=3), now)
    assert 150 <= len(minutes) <= 181
    assert max(minutes["ts"]) <= now and minutes["ts"] == tuple(sorted(minutes["ts"]))
    assert all(
        h >= max(o, c) >= min(o, c) >= low
        for o, h, low, c in zip(
            minutes["open"], minutes["high"], minutes["low"], minutes["close"], strict=True
        )
    )
    days = data.bars(symbol, "1d", now - timedelta(days=60), now)
    assert 58 <= len(days) <= 61
    assert data.symbol_info(symbol)["lot_size"] == Decimal(lot)


@LIVE
@pytest.mark.parametrize(
    ("factory", "symbol"),
    [(BinanceData, "BTCUSDT"), (CoinbaseData, "BTC-USD"), (KrakenData, "XBT/USD")],
)
def test_live_websocket_streams_trades_quotes_and_book(factory, symbol) -> None:
    async def run() -> list[Any]:
        events: list[Any] = []
        stream = factory().stream([symbol], ["trades", "quotes", "book"])
        try:
            async with asyncio.timeout(10):
                async for event in stream:
                    events.append(event)
        except TimeoutError:
            pass
        finally:
            await stream.aclose()
        return events

    events = asyncio.run(run())
    kinds = {e.kind for e in events}
    assert {"trade", "quote", "book", "book_delta"} <= kinds, kinds
    snapshot = next(e for e in events if isinstance(e, BookSnapshot))
    assert snapshot.bids[0].price < snapshot.asks[0].price
    assert not [e for e in events if isinstance(e, LogEvent) and e.level != "info"]


def test_spot_broker_events_raise_when_the_user_stream_gives_up(monkeypatch) -> None:
    monkeypatch.setenv("BINANCE_TESTNET_API_KEY", KEY)
    monkeypatch.setenv("BINANCE_TESTNET_API_SECRET", SECRET)
    monkeypatch.setattr(
        _http, "get_json", lambda url, **kw: {"serverTime": int(time.time() * 1000)}
    )
    sent: list[dict[str, Any]] = []

    class Socket:
        async def send(self, text: str) -> None:
            sent.append(json.loads(text))

    async def stream(url, subscribe=(), *, decode=None, on_connect=None, **kwargs):
        await on_connect(Socket())
        yield wire({"id": sent[0]["id"], "status": 200, "result": {"subscriptionId": 0}})
        raise AdapterError("websocket failed after 3 retries: boom")

    monkeypatch.setattr("vietquant.adapters._ws.stream_messages", stream)

    async def main() -> list[Any]:
        broker = BinanceTestnetBroker()
        await broker.connect()
        seen: list[Any] = []
        with pytest.raises(AdapterError, match="user stream stopped"):
            async for event in broker.events():
                seen.append(event)
        await broker.close()
        return seen

    seen = asyncio.run(main())
    assert any(isinstance(e, LogEvent) and "stopped" in e.message for e in seen)
