"""Binance USD-M wire core: book sync, decoders, request builders (sans-IO, fixtures only).

``captured_*.json`` hold public data captured from the mainnet futures streams and REST on
2026-12-08 (depth trimmed to a price band, nothing else edited); ``synthetic_user.json`` follows
the documented user-data schemas with invented values.
"""

from __future__ import annotations

import bisect
import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from vietquant.adapters import binance_usdm_wire as w
from vietquant.adapters._crypto import decode_decimal
from vietquant.adapters.base import AdapterError, OrderRequest
from vietquant.core.domain import Side
from vietquant.runtime.events import (
    AccountEvent,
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
H8 = 8 * 3600 * 10**9


def fixture(name: str) -> Any:
    return json.loads((FIXTURES / name).read_text(), parse_float=Decimal)


def wire(obj: Any) -> Any:
    """What the I/O shell hands the core: JSON decoded with exact decimals."""
    return decode_decimal(json.dumps(obj, default=str))


DEPTH = fixture("captured_depth.json")
MARKET = fixture("captured_market.json")
USER = fixture("synthetic_user.json")


def test_selftest_is_clean() -> None:
    assert w.selftest() == []


# ===================================================================================== signing
def test_signature_equals_the_documented_example() -> None:
    secret = "2b5eb11e18796d12d88f13dc27dbbd02c2cc51ff7059765ed9821957d82bb4d9"
    params = {
        "symbol": "BTCUSDT",
        "side": "BUY",
        "type": "LIMIT",
        "quantity": "1",
        "price": "9000",
        "timeInForce": "GTC",
    }
    query = w.signed_query(secret, params, timestamp_ms=1591702613943, recv_window_ms=5000)
    # docs: signature over "symbol=..&timeInForce=GTC&recvWindow=5000&timestamp=1591702613943"
    body, signature = query.rsplit("&signature=", 1)
    assert body == (
        "symbol=BTCUSDT&side=BUY&type=LIMIT&quantity=1&price=9000&timeInForce=GTC"
        "&recvWindow=5000&timestamp=1591702613943"
    )
    assert signature == "3c661234138461fcc7a7d8746c6558c9842d4e10870d2ecbedf7777cad694af9"
    assert secret not in query


def test_query_values_that_need_percent_encoding_are_refused() -> None:
    assert w.encode_query({"a": "x:y/z.1-2_3~"}) == "a=x:y/z.1-2_3~"
    for bad in ("a b", "a&b", "a=b", "é", "a+b", ""):
        with pytest.raises(ValueError, match="percent-encoding"):
            w.encode_query({"newClientOrderId": bad})


# ================================================================================ order params
def request(**kw: Any) -> OrderRequest:
    base: dict[str, Any] = {
        "client_order_id": "vq-1",
        "instrument": "BINANCE_USDM:BTCUSDT",
        "side": Side.BUY,
        "quantity": Decimal("0.010"),
        "order_type": "limit",
        "price": Decimal("47000.0"),
        "time_in_force": "gtc",
    }
    base.update(kw)
    return OrderRequest(**base)


def test_order_params_for_every_supported_shape() -> None:
    gtc = w.order_params(request())
    assert gtc == {
        "symbol": "BTCUSDT",
        "side": "BUY",
        "quantity": "0.010",
        "newClientOrderId": "vq-1",
        "newOrderRespType": "ACK",
        "type": "LIMIT",
        "price": "47000.0",
        "timeInForce": "GTC",
    }
    assert w.order_params(request(time_in_force="ioc"))["timeInForce"] == "IOC"
    assert w.order_params(request(time_in_force="fok"))["timeInForce"] == "FOK"
    post_only = w.order_params(request(time_in_force="post_only", side=Side.SELL))
    assert post_only["timeInForce"] == "GTX" and post_only["side"] == "SELL"
    market = w.order_params(request(order_type="market", price=None, time_in_force="day"))
    assert market["type"] == "MARKET" and "price" not in market and "timeInForce" not in market
    for spelling in ("1", "true", "TRUE", "yes", "on", "On", " 1 "):
        assert w.order_params(request(tags={"reduce_only": spelling}))["reduceOnly"] == "true"
    for spelling in ("0", "false", "", "no", "off"):
        assert "reduceOnly" not in w.order_params(request(tags={"reduce_only": spelling}))
    assert "reduceOnly" not in w.order_params(request())
    # exponent notation never reaches the wire
    assert w.order_params(request(quantity=Decimal("1E-3"), price=Decimal("5E+4")))["quantity"] == (
        "0.001"
    )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"instrument": "BINANCE:BTCUSDT"}, "BINANCE_USDM"),
        ({"client_order_id": "bad id!"}, "client_order_id"),
        ({"client_order_id": "x" * 37}, "client_order_id"),
        ({"quantity": Decimal(0)}, "quantity"),
        ({"price": None}, "price"),
        ({"price": Decimal(-1)}, "price"),
        ({"time_in_force": "day"}, "time_in_force"),
        ({"order_type": "stop"}, "order_type"),
    ],
)
def test_order_params_refuse_what_binance_would_not_accept(
    change: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        w.order_params(request(**change))


# ================================================================================ stream names
def test_stream_names_route_to_the_documented_endpoints() -> None:
    public, market = w.stream_names(["BTC/USDT", "ETHUSDT"], list(w.CHANNELS))
    assert public == [
        "btcusdt@depth@100ms",
        "btcusdt@bookTicker",
        "ethusdt@depth@100ms",
        "ethusdt@bookTicker",
    ]
    assert market == [
        "btcusdt@aggTrade",
        "btcusdt@markPrice@1s",
        "ethusdt@aggTrade",
        "ethusdt@markPrice@1s",
    ]
    assert w.stream_names(["BTCUSDT"], ["book"], depth_interval_ms=250) == (["btcusdt@depth"], [])
    assert w.stream_names(["BTCUSDT"], ["funding"], funding_speed="3s") == (
        [],
        ["btcusdt@markPrice"],
    )
    assert (
        w.ws_stream_url("wss://fstream.binance.com/", "market", market[:1])
        == "wss://fstream.binance.com/market/stream?streams=btcusdt@aggTrade"
    )
    for bad in (["bars"], []):
        with pytest.raises(ValueError, match="support"):
            w.stream_names(["BTCUSDT"], bad)
    with pytest.raises(ValueError, match="depth_interval_ms"):
        w.stream_names(["BTCUSDT"], ["book"], depth_interval_ms=50)
    with pytest.raises(ValueError, match="endpoint"):
        w.ws_stream_url("wss://x", "private", [])


def test_symbols_normalise() -> None:
    for text in ("btc/usdt", "BTC-USDT", "BTCUSDT", "BINANCE_USDM:BTCUSDT"):
        assert w.normalize_symbol(text) == "BTCUSDT"
    for bad in ("", "B", "BTC USDT", "BTC!USDT", "BINANCE:BTCUSDT", 5):
        with pytest.raises(ValueError, match="symbol"):
            w.normalize_symbol(bad)  # type: ignore[arg-type]


# ====================================================================== book sync, real data
@pytest.mark.parametrize("symbol", ["BTCUSDT", "ETHUSDT"])
def test_captured_depth_syncs_without_gaps_and_matches_book_ticker(symbol: str) -> None:
    """Replays 40 consecutive captured diffs; the local top of book must equal the captured
    bookTicker after every diff (checked against an independent stream)."""
    capture = DEPTH[symbol]
    snapshot = capture["snapshot"]
    sync = w.UsdmBookSync(f"BINANCE_USDM:{symbol}")
    ticks = sorted(capture["bookTicker"], key=lambda t: t["u"])
    update_ids = [t["u"] for t in ticks]

    snap = sync.load_snapshot(snapshot, 7)
    assert snap.sequence == snapshot["lastUpdateId"]
    assert snap.ts_event == snapshot["T"] * 1_000_000 and snap.ts_init == 7
    assert all(a.price > b.price for a, b in zip(snap.bids, snap.bids[1:], strict=False))

    dropped = applied = deltas = 0
    previous = None
    for diff in capture["diffs"]:
        events, status = sync.feed(diff, 9)
        assert status == "ok", sync.reason
        if diff["u"] < snapshot["lastUpdateId"]:
            assert events == []  # older than the snapshot: dropped, not applied
            dropped += 1
            continue
        applied += 1
        deltas += len(events)
        assert all(e.sequence == diff["u"] and e.ts_event == diff["T"] * 1_000_000 for e in events)
        assert previous is None or diff["pu"] == previous  # the captured stream is contiguous
        previous = diff["u"]
        tick = ticks[bisect.bisect_right(update_ids, diff["u"]) - 1]
        assert sync.book.best_bid() == (Decimal(tick["b"]), Decimal(tick["B"]))
        assert sync.book.best_ask() == (Decimal(tick["a"]), Decimal(tick["A"]))
        assert not sync.book.crossed()
    assert dropped == 2 and applied == 40 and deltas > 400
    assert sync.gaps == 0 and sync.live and sync.last_id == capture["diffs"][-1]["u"]


@pytest.mark.parametrize("symbol", ["BTCUSDT", "ETHUSDT"])
def test_a_missing_diff_in_captured_data_is_a_gap_and_resync_recovers(symbol: str) -> None:
    capture = DEPTH[symbol]
    snapshot = capture["snapshot"]
    diffs = [d for d in capture["diffs"] if d["u"] >= snapshot["lastUpdateId"]]
    sync = w.UsdmBookSync("X")
    sync.load_snapshot(snapshot, 0)
    assert sync.feed(diffs[0], 0)[1] == "ok"
    assert sync.feed(diffs[1], 0)[1] == "ok"
    events, status = sync.feed(diffs[3], 0)  # diffs[2] lost
    assert (events, status) == ([], "gap")
    assert f"pu {diffs[3]['pu']} != previous u {diffs[1]['u']}" in sync.reason
    assert sync.gaps == 1 and not sync.live
    assert sync.feed(diffs[4], 0) == ([], "need_snapshot")
    # the same snapshot is now too old for diffs[3]: another gap, then a fresh one works
    sync.load_snapshot(snapshot, 0)
    assert sync.feed(diffs[3], 0)[1] == "gap" and "does not connect" in sync.reason
    fresh = {**snapshot, "lastUpdateId": diffs[3]["u"]}
    sync.load_snapshot(fresh, 0)
    assert sync.feed(diffs[3], 0)[1] == "ok"  # u == lastUpdateId is still processed
    assert sync.feed(diffs[4], 0)[1] == "ok"


# ==================================================================== book sync rules (synth)
def snapshot(last_id: int = 100) -> dict[str, Any]:
    return {
        "lastUpdateId": last_id,
        "E": 5,
        "T": 4,
        "bids": [["10", "1"], ["9", "2"]],
        "asks": [["11", "1"], ["12", "2"]],
    }


def diff(first: int, last: int, prev: int, bids: Any = (), asks: Any = ()) -> dict[str, Any]:
    return {"U": first, "u": last, "pu": prev, "T": 6, "b": list(bids), "a": list(asks)}


def test_book_sync_follows_the_documented_futures_rules() -> None:
    sync = w.UsdmBookSync("BINANCE_USDM:BTCUSDT")
    assert sync.feed(diff(1, 2, 0), 0) == ([], "need_snapshot")
    sync.load_snapshot(snapshot(100), 0)
    assert sync.feed(diff(90, 99, 80), 0) == ([], "ok")  # u < lastUpdateId: dropped
    events, status = sync.feed(diff(95, 101, 99, [["10", "5"], ["8", "1"]], [["11", "0"]]), 0)
    assert status == "ok" and [(e.side, e.price, e.size) for e in events] == [
        (Side.BUY, Decimal(10), Decimal(5)),
        (Side.BUY, Decimal(8), Decimal(1)),
        (Side.SELL, Decimal(11), Decimal(0)),
    ]
    assert all(e.sequence == 101 and e.ts_event == 6_000_000 for e in events)
    assert sync.book.asks == {Decimal(12): Decimal(2)}  # size 0 removed the level
    assert sync.book.bids[Decimal(10)] == Decimal(5)
    assert sync.feed(diff(102, 104, 101, [], [["13", "1"]]), 0)[1] == "ok"
    # removing a level that is not in the book is normal (docs, step 9)
    assert sync.feed(diff(105, 105, 104, [["7", "0"]]), 0)[1] == "ok"
    events, status = sync.feed(diff(107, 108, 106), 0)  # pu != previous u
    assert (events, status) == ([], "gap") and sync.gaps == 1
    assert sync.feed(diff(109, 110, 108), 0)[1] == "need_snapshot"


def test_first_diff_must_connect_to_the_snapshot() -> None:
    for first, last, prev, ok in [
        (100, 100, 99, True),  # u == lastUpdateId, U <= lastUpdateId: documented first event
        (101, 103, 100, True),  # pu == lastUpdateId: nothing missing between snapshot and diff
        (50, 150, 49, True),  # straddles
        (101, 103, 99, False),  # starts after the snapshot and skips update 100
        (110, 120, 109, False),
    ]:
        sync = w.UsdmBookSync("X")
        sync.load_snapshot(snapshot(100), 0)
        assert (sync.feed(diff(first, last, prev), 0)[1] == "ok") is ok, (first, last, prev)
    sync = w.UsdmBookSync("X")
    sync.load_snapshot(snapshot(100), 0)
    sync.feed(diff(110, 120, 109), 0)
    assert "does not connect" in sync.reason


def test_a_crossed_book_is_a_gap_and_reset_forgets_everything() -> None:
    sync = w.UsdmBookSync("X")
    sync.load_snapshot(snapshot(100), 0)
    assert sync.feed(diff(95, 101, 99, [["11.5", "1"]]), 0) == ([], "gap")
    assert sync.reason == "book crossed after a diff"
    sync.load_snapshot(snapshot(100), 0)
    assert sync.feed(diff(95, 101, 99), 0)[1] == "ok"
    sync.reset()
    assert sync.last_id == 0 and not sync.book.bids and not sync.live
    assert sync.feed(diff(95, 101, 99), 0) == ([], "need_snapshot")


def test_malformed_depth_messages_raise() -> None:
    sync = w.UsdmBookSync("X")
    with pytest.raises(AdapterError, match="snapshot malformed"):
        sync.load_snapshot({"bids": [], "asks": []}, 0)
    sync.load_snapshot(snapshot(), 0)
    with pytest.raises(AdapterError, match="depthUpdate malformed"):
        sync.feed({"U": 1, "u": 2, "b": [], "a": []}, 0)  # no pu
    with pytest.raises(AdapterError, match="depthUpdate malformed"):
        sync.feed({"U": 99, "u": 101, "pu": 98, "b": [["x", "1"]], "a": []}, 0)


# ======================================================================== market decoding
def captured(kind: str) -> list[dict[str, Any]]:
    return [m["data"] for m in MARKET["stream"][kind]]


def test_agg_trades_decode_with_the_aggressor_from_the_maker_flag() -> None:
    rows = captured("aggTrade")
    assert {r["m"] for r in rows} == {True, False}
    for raw in rows:
        (tick,) = w.decode_market_message(wire(raw), 5)
        assert isinstance(tick, TradeTick)
        assert tick.instrument == f"BINANCE_USDM:{raw['s']}"
        assert tick.aggressor is (Side.SELL if raw["m"] else Side.BUY)  # buyer is maker: seller hit
        assert tick.price == Decimal(raw["p"]) and tick.size == Decimal(raw["q"])
        assert tick.trade_id == str(raw["a"])
        assert tick.ts_event == raw["T"] * 1_000_000 and tick.ts_init == 5


def test_book_ticker_uses_the_exchange_transaction_time() -> None:
    for raw in captured("bookTicker"):
        (quote,) = w.decode_market_message(wire(raw), 5)
        assert isinstance(quote, QuoteTick)
        assert quote.ts_event == raw["T"] * 1_000_000
        assert (quote.bid, quote.bid_size) == (Decimal(raw["b"]), Decimal(raw["B"]))
        assert (quote.ask, quote.ask_size) == (Decimal(raw["a"]), Decimal(raw["A"]))
    only_event_time = {k: v for k, v in captured("bookTicker")[0].items() if k != "T"}
    (quote,) = w.decode_market_message(wire(only_event_time), 5)
    assert quote.ts_event == only_event_time["E"] * 1_000_000


def test_mark_price_becomes_a_funding_event() -> None:
    intervals = w.parse_funding_info(MARKET["rest"]["fundingInfo"])
    assert intervals["GTCUSDT"] == 4 * 3600 * 10**9 and intervals["BTCUSDT"] == H8
    for raw in captured("markPriceUpdate"):
        (event,) = w.decode_market_message(wire(raw), 5, intervals)
        assert isinstance(event, FundingEvent) and not event.settled
        assert event.instrument == f"BINANCE_USDM:{raw['s']}"
        assert event.rate == Decimal(raw["r"]) and event.interval_ns == H8
        assert event.mark_price == Decimal(raw["p"]) and event.index_price == Decimal(raw["i"])
        assert event.next_funding_ns == raw["T"] * 1_000_000
        assert event.ts_event == raw["E"] * 1_000_000 and event.open_interest is None
    # a symbol that fundingInfo lists with another interval, and one it does not list
    raw = {**captured("markPriceUpdate")[0], "s": "GTCUSDT"}
    assert w.decode_market_message(wire(raw), 5, intervals)[0].interval_ns == 4 * 3600 * 10**9
    raw = {**raw, "s": "NEWUSDT"}
    assert w.decode_market_message(wire(raw), 5, intervals)[0].interval_ns == (
        w.DEFAULT_FUNDING_INTERVAL_NS
    )


def test_unknown_and_malformed_market_messages() -> None:
    assert w.decode_market_message({"e": "kline"}, 0) == []
    assert w.decode_market_message({"result": None, "id": 1}, 0) == []
    with pytest.raises(AdapterError, match="malformed aggTrade"):
        w.decode_market_message({"e": "aggTrade", "s": "BTCUSDT"}, 0)
    broken = {**captured("markPriceUpdate")[0], "r": ""}
    with pytest.raises(AdapterError, match="malformed markPriceUpdate"):
        w.decode_market_message(wire(broken), 0)
    assert w.unwrap_stream({"result": None, "id": 1}) is None
    assert w.unwrap_stream([1]) is None
    name, data = w.unwrap_stream(MARKET["stream"]["aggTrade"][0])  # type: ignore[misc]
    assert name.endswith("@aggTrade") and data["e"] == "aggTrade"


# ============================================================================ REST decoding
def test_symbol_rules_come_from_the_exchange_filters() -> None:
    info = w.parse_symbol_info(MARKET["rest"]["exchangeInfo"], "btc/usdt")
    assert info["symbol"] == "BTCUSDT" and info["contract_type"] == "PERPETUAL"
    assert info["tick_size"] == Decimal("0.10") and info["lot_size"] == Decimal("0.001")
    assert info["min_qty"] == Decimal("0.001") and info["max_qty"] == Decimal(1000)
    assert info["market_max_qty"] == Decimal(120) and info["min_notional"] == Decimal(50)
    assert info["status"] == "TRADING" and "LIMIT" in info["order_types"]
    assert "GTX" in info["time_in_force"]
    eth = w.parse_symbol_info(MARKET["rest"]["exchangeInfo"], "ETHUSDT")
    assert eth["tick_size"] == Decimal("0.01") and eth["min_notional"] == Decimal(20)
    with pytest.raises(AdapterError, match="not listed"):
        w.parse_symbol_info(MARKET["rest"]["exchangeInfo"], "DOGEUSDT")
    with pytest.raises(AdapterError, match="unexpected payload"):
        w.parse_symbol_info({"nope": 1}, "BTCUSDT")
    broken = json.loads(json.dumps(MARKET["rest"]["exchangeInfo"], default=str))
    broken["symbols"][0]["filters"] = []
    with pytest.raises(AdapterError, match="unexpected payload"):
        w.parse_symbol_info(broken, "BTCUSDT")


def test_kline_rows_are_stamped_at_bar_close() -> None:
    rows = MARKET["rest"]["klines_BTCUSDT_1m"]
    close_ms, o, h, low, c, v = w.parse_kline_row(rows[0])
    assert close_ms == rows[0][6] + 1 and close_ms - rows[0][0] == 60_000
    assert (o, h, low, c, v) == tuple(Decimal(rows[0][i]) for i in range(1, 6))
    for bad in ([], [1, 2, 3], [0, "x", "1", "1", "1", "1", 5]):
        with pytest.raises(AdapterError, match="malformed row"):
            w.parse_kline_row(bad)


def test_funding_history_is_settled_and_eight_hours_apart() -> None:
    rows = MARKET["rest"]["fundingRate_BTCUSDT"]
    intervals = w.parse_funding_info(MARKET["rest"]["fundingInfo"])
    events = w.decode_funding_history(rows, 3, intervals)
    assert len(events) == len(rows) and all(e.settled for e in events)
    assert all(e.interval_ns == H8 and e.next_funding_ns == 0 for e in events)
    assert events[0].ts_event == rows[0]["fundingTime"] * 1_000_000
    assert events[0].rate == Decimal(rows[0]["fundingRate"])
    assert events[0].mark_price == Decimal(rows[0]["markPrice"])
    gaps = {
        round((b.ts_event - a.ts_event) / 3.6e12) for a, b in zip(events, events[1:], strict=False)
    }
    assert gaps == {8}  # the venue's spacing matches fundingInfo's 8 hours
    empty_mark = [{**rows[0], "markPrice": ""}]
    assert w.decode_funding_history(empty_mark, 3)[0].mark_price is None
    with pytest.raises(AdapterError, match="fundingRate"):
        w.decode_funding_history([{"symbol": "BTCUSDT"}], 3)
    with pytest.raises(AdapterError, match="fundingInfo"):
        w.parse_funding_info([{"symbol": "X", "fundingIntervalHours": 0}])


# ============================================================================ user data stream
def events_of(raw: dict[str, Any]) -> list[Any]:
    return w.decode_user_event(wire(raw), 11)[0]


def test_order_life_cycle_decodes_to_order_and_fill_events() -> None:
    updates = USER["order_trade_update"]

    (new,) = events_of(updates["new"])
    assert isinstance(new, OrderEvent) and new.state is OrderState.ACCEPTED
    assert (new.client_order_id, new.venue_order_id) == ("vq-0001", "8886774")
    assert new.instrument == "BINANCE_USDM:BTCUSDT" and new.side is Side.BUY
    assert new.order_type == "limit" and new.price == Decimal("47000.00")
    assert new.quantity == Decimal("0.010") and new.filled == 0 and new.reason == ""

    fill, order = events_of(updates["partial_fill_maker"])
    assert isinstance(fill, FillEvent) and isinstance(order, OrderEvent)
    assert fill.liquidity == "maker" and fill.fee == Decimal("0.00376")
    assert (fill.price, fill.quantity, fill.trade_id) == (
        Decimal("47000.00"),
        Decimal("0.004"),
        "109100866",
    )
    assert fill.client_order_id == "vq-0001" and fill.side is Side.BUY
    assert order.state is OrderState.PARTIALLY_FILLED and order.filled == Decimal("0.004")
    assert fill.ts_event == order.ts_event == 1796702901000 * 1_000_000

    fill, order = events_of(updates["fill_maker_rebate"])
    assert fill.fee == Decimal("-0.00564")  # a rebate stays negative, as the venue reports it
    assert order.state is OrderState.FILLED and order.filled == Decimal("0.010")

    fill, order = events_of(updates["fill_taker_market_reduce_only"])
    assert (
        fill.liquidity == "taker" and fill.side is Side.SELL and fill.price == Decimal("46990.10")
    )
    assert order.order_type == "market" and order.price is None and order.state is OrderState.FILLED

    (canceled,) = events_of(updates["canceled"])
    assert canceled.state is OrderState.CANCELED and canceled.client_order_id == "vq-0004"

    expired = events_of(updates["expired_ioc"])[-1]
    assert expired.state is OrderState.EXPIRED and "IOC order could not be filled" in expired.reason
    assert expired.filled == Decimal("0.003")


def test_commission_in_an_unconvertible_asset_is_flagged_not_invented() -> None:
    warn, fill, order = events_of(USER["order_trade_update"]["bnb_fee"])
    assert isinstance(warn, LogEvent) and warn.level == "warning"
    assert warn.data["asset"] == "BNB" and warn.data["commission"] == "0.00031"
    assert fill.fee == 0 and order.state is OrderState.FILLED
    # base-asset commission is converted at the fill price
    raw = json.loads(json.dumps(USER["order_trade_update"]["bnb_fee"], default=str))
    raw["o"].update({"N": "BTC", "n": "0.00001", "L": "47010.00"})
    fill = events_of(raw)[0]
    assert fill.fee == Decimal("0.00001") * Decimal("47010.00")


def test_amendments_transients_and_liquidations() -> None:
    updates = USER["order_trade_update"]
    assert events_of(updates["amendment"]) == []
    raw = json.loads(json.dumps(updates["new"], default=str))
    raw["o"]["X"] = "PENDING_CANCEL"
    assert events_of(raw) == []
    (liq,) = events_of(updates["liquidation"])
    assert liq.client_order_id.startswith("autoclose-") and liq.order_type == "liquidation"
    warn, order = events_of(updates["calculated"])
    assert isinstance(warn, LogEvent) and warn.message == "liquidation execution"
    assert order.state is OrderState.FILLED
    with pytest.raises(AdapterError, match="ORDER_TRADE_UPDATE malformed"):
        events_of({"e": "ORDER_TRADE_UPDATE", "E": 1, "T": 1, "o": {"X": "NEW"}})


def test_a_trade_under_an_unmapped_order_status_keeps_its_fill_and_is_named_once() -> None:
    raw = json.loads(json.dumps(USER["order_trade_update"]["partial_fill_maker"], default=str))
    raw["o"]["X"] = "PAUSED"  # a status this adapter does not map
    logged: set[str] = set()
    fill, warn = w.decode_user_event(wire(raw), 11, logged)[0]
    assert isinstance(fill, FillEvent) and fill.quantity == Decimal("0.004")
    assert isinstance(warn, LogEvent) and "'PAUSED'" in warn.message and warn.level == "warning"
    assert w.decode_user_event(wire(raw), 11, logged)[0] == [fill]  # the order's state is kept
    raw["o"]["x"] = "NEW"
    assert w.decode_user_event(wire(raw), 11, logged)[0] == []


@pytest.mark.parametrize(
    ("changes", "code"),
    [
        ({"f": "GTX", "er": "0"}, "would_take"),  # a post-only order that would have crossed
        ({"f": "IOC", "er": "2"}, "no_match"),
        ({"f": "FOK", "er": "0"}, "no_match"),
        ({"X": "EXPIRED_IN_MATCH", "er": "1"}, "self_trade"),
        ({"f": "GTX", "er": "5"}, ""),  # liquidation: not the order's own answer
        ({"o": "MARKET", "f": "IOC", "er": "9"}, ""),
    ],
)
def test_an_expiry_the_order_asked_for_is_marked(changes: dict[str, str], code: str) -> None:
    raw = json.loads(json.dumps(USER["order_trade_update"]["new"], default=str))
    raw["o"].update({"x": "EXPIRED", "X": "EXPIRED", **changes})
    (expired,) = events_of(raw)
    assert expired.state is OrderState.EXPIRED and expired.reason_code == code


def test_account_update_gives_account_and_position_events() -> None:
    events = events_of(USER["account_update"]["order"])
    account, btc, eth = events
    assert isinstance(account, AccountEvent) and account.currency == "USDT"
    assert account.cash == account.equity == Decimal("122624.12345678")
    assert account.buying_power == Decimal("100.12345678")
    assert isinstance(btc, PositionEvent) and btc.instrument == "BINANCE_USDM:BTCUSDT"
    assert btc.quantity == Decimal("-0.010") and btc.average_price == Decimal("47010.00")
    assert btc.realized_pnl == Decimal(200) and btc.settled == btc.quantity
    assert eth.quantity == 0  # a closed position is reported as flat, not dropped
    assert btc.ts_event == 1796702903003 * 1_000_000

    account, note = events_of(USER["account_update"]["funding_fee"])
    assert isinstance(account, AccountEvent) and isinstance(note, LogEvent)
    assert note.message == "funding fee" and note.data["change"] == "-4.12345678"
    assert note.data["symbol"] == "BTCUSDT" and note.level == "info"


def test_other_user_events_and_wrapping() -> None:
    other = USER["other_user_events"]
    (margin,) = events_of(other["margin_call"])
    assert isinstance(margin, LogEvent) and margin.level == "warning"
    assert margin.data["symbols"] == "BTCUSDT"
    (note,), expired = w.decode_user_event(wire(other["listen_key_expired"]), 0)
    assert expired and note.level == "error" and "listenKey" in note.message
    assert "EXAMPLE" not in json.dumps(note.to_dict())  # the key itself is never copied
    assert events_of(other["trade_lite"]) == []
    assert events_of(other["account_config_update"]) == []
    assert w.decode_user_event({"result": None}, 0) == ([], False)
    assert w.decode_user_event("junk", 0) == ([], False)
    wrapped = {"stream": "listenkey", "data": USER["order_trade_update"]["new"]}
    assert len(events_of(wrapped)) == 1
    with pytest.raises(AdapterError, match="ACCOUNT_UPDATE malformed"):
        events_of({"e": "ACCOUNT_UPDATE", "E": 1, "a": {"B": [{"a": "USDT"}]}})


def test_rest_snapshots_decode_to_events() -> None:
    rest = USER["rest"]
    first, second = (w.decode_open_order(wire(r), 5) for r in rest["open_orders"])
    assert first.state is OrderState.ACCEPTED and first.venue_order_id == "8886774"
    assert second.state is OrderState.PARTIALLY_FILLED and second.filled == Decimal("0.003")
    assert second.side is Side.SELL and second.instrument == "BINANCE_USDM:ETHUSDT"
    assert w.decode_open_order({**wire(rest["open_orders"][0]), "status": "PENDING"}, 5) is None
    with pytest.raises(AdapterError, match="openOrders"):
        w.decode_open_order({"status": "NEW"}, 5)

    positions = w.decode_position_risk(wire(rest["position_risk_v3"]), 5)
    assert [p.instrument for p in positions] == ["BINANCE_USDM:BTCUSDT"]  # the flat row is skipped
    assert positions[0].quantity == Decimal("-0.010")
    assert positions[0].average_price == Decimal("47010.00")
    assert positions[0].ts_event == 1796702903003 * 1_000_000

    account = w.decode_account(wire(rest["account_v3"]), 5, "USDT")
    assert account.cash == Decimal("126.72469206") and account.equity == Decimal("126.62469206")
    assert account.buying_power == Decimal("103.11469206")
    assert account.margin_used == Decimal("23.51000000")
    with pytest.raises(AdapterError, match="account"):
        w.decode_account({"totalWalletBalance": "1"}, 5)
    with pytest.raises(AdapterError, match="positionRisk"):
        w.decode_position_risk([{"symbol": "X"}], 5)
