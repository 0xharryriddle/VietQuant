"""Sans-IO core of the Hyperliquid adapter: decoders, builders and L1 signing.

Expected values come from three places and say which in each test:

* ``signing_vectors.json``: outputs of the official Python SDK 0.24.1 and eth-account;
* captured public mainnet messages and responses of 2026-12-08 (``ws_*.jsonl``, ``info_*.json``);
* the documentation's own examples and rules, quoted in the test.
"""

from __future__ import annotations

import base64
import copy
import json
import zlib
from decimal import Decimal

import pytest
from hyperliquid_support import CAPTURE_DATE, SDK_KEY, info, market, user, vectors

from vietquant.adapters import eth_sign
from vietquant.adapters import hyperliquid_wire as w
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

VECTORS = vectors()
INFO = info()
NS = 1_000_000


# ------------------------------------------------------------------------------------ signing
def _action(case: dict) -> dict:
    """Rebuild the action of a vector with VietQuant's builders (or take the raw dummy)."""
    request, action = case["request"], case["action"]
    if request is not None:
        orders = [
            w.order_wire(
                o["asset"],
                o["is_buy"],
                Decimal(o["price"]),
                Decimal(o["size"]),
                tif=o["tif"],
                reduce_only=o["reduce_only"],
                cloid=o["cloid"],
            )
            for o in request["orders"]
        ]
        return w.order_action(orders, request["grouping"])
    if action["type"] == "cancel":
        return w.cancel_action([(c["a"], c["o"]) for c in action["cancels"]])
    if action["type"] == "cancelByCloid":
        return w.cancel_by_cloid_action([(c["asset"], c["cloid"]) for c in action["cancels"]])
    if action["type"] == "scheduleCancel":
        return w.schedule_cancel_action(action.get("time"))
    return action


@pytest.mark.parametrize("case", VECTORS["l1"], ids=lambda c: c["name"])
def test_l1_action_bytes_hash_and_signatures_equal_the_sdk(case: dict) -> None:
    action = _action(case)
    assert json.dumps(action) == json.dumps(case["action"])  # same keys in the same order
    assert w.pack(action).hex() == case["msgpack"]
    kwargs = {"vault_address": case["vault"], "expires_after": case["expires_after"]}
    digest = w.action_hash(action, case["nonce"], **kwargs)
    assert "0x" + digest.hex() == case["action_hash"]
    for label, key, mainnet in (
        ("mainnet", SDK_KEY, True),
        ("testnet", SDK_KEY, False),
        ("testnet_second_key", VECTORS["second_key"], False),
    ):
        got = w.sign_l1_action(key, action, case["nonce"], mainnet=mainnet, **kwargs)
        assert got == case["signatures"][label], label
        signer = w.recover_l1_signer(action, case["nonce"], got, mainnet=mainnet, **kwargs)
        assert signer == eth_sign.address_of(key)


def test_sdk_published_test_values_are_in_the_vectors() -> None:
    """tests/signing_test.py of the SDK asserts these; they must also come out of our code."""
    by_name = {c["name"]: c for c in VECTORS["l1"]}
    assert by_name["eth-ioc-sdk-test"]["action_hash"] == (
        "0x0fcbeda5ae3c4950a548021552a4fea2226858c4453571bf3f24ba017eac2908"
    )
    mainnet = by_name["sdk-test-dummy"]["signatures"]["mainnet"]
    assert mainnet["r"] == "0x53749d5b30552aeb2fca34b530185976545bb22d0b3ce6f62e31be961a59298"
    assert mainnet["v"] == 27
    assert by_name["gtc-cloid-sdk-test"]["signatures"]["testnet"]["v"] == 28


def test_a_signature_depends_on_network_nonce_vault_and_expiry() -> None:
    action = w.order_action([w.order_wire(0, True, Decimal("100"), Decimal("1"))])
    base = w.sign_l1_action(SDK_KEY, action, 1, mainnet=True)
    assert base != w.sign_l1_action(SDK_KEY, action, 1, mainnet=False)
    assert base != w.sign_l1_action(SDK_KEY, action, 2, mainnet=True)
    assert base != w.sign_l1_action(SDK_KEY, action, 1, mainnet=True, expires_after=5)
    vault = "0x1719884eb866cb12b2287399b15f7db5e7d775ea"
    assert base != w.sign_l1_action(SDK_KEY, action, 1, mainnet=True, vault_address=vault)


def test_exchange_payload_matches_the_sdk_post_body_shape() -> None:
    action = w.cancel_action([(0, 1)])
    signature = w.sign_l1_action(SDK_KEY, action, 7, mainnet=False)
    payload = w.exchange_payload(action, 7, signature)
    assert payload == {
        "action": action,
        "nonce": 7,
        "signature": signature,
        "vaultAddress": None,
        "expiresAfter": None,
    }
    vault = "0x1719884EB866CB12B2287399B15F7DB5E7D775EA"
    assert w.exchange_payload(action, 7, signature, vault_address=vault)["vaultAddress"] == (
        vault.lower()
    )


@pytest.mark.parametrize("case", VECTORS["msgpack"], ids=lambda c: c["name"])
def test_msgpack_encoder_is_byte_identical_to_msgpack_packb(case: dict) -> None:
    assert w.pack(case["value"]).hex() == case["hex"]


def test_msgpack_encoder_against_the_library_on_sizes_the_vectors_skip() -> None:
    msgpack = pytest.importorskip("msgpack")
    values = [
        "x" * 65536,
        "é" * 40000,
        list(range(70000)),
        {str(i): i for i in range(70000)},
        b"\x00" * 300,
        b"\x01" * 70000,
        2**63 + 5,
        -(2**63),
    ]
    for value in values:
        assert w.pack(value) == msgpack.packb(value)


@pytest.mark.parametrize("value", [1.5, Decimal("1"), {1, 2}, object()])
def test_msgpack_encoder_refuses_what_must_be_converted_first(value: object) -> None:
    with pytest.raises(TypeError):
        w.pack({"x": value})


def test_msgpack_encoder_refuses_integers_beyond_64_bits() -> None:
    for value in (2**64, -(2**63) - 1):
        with pytest.raises(OverflowError):
            w.pack(value)


@pytest.mark.parametrize("case", VECTORS["float_to_wire"], ids=lambda c: c["input"])
def test_decimal_to_wire_equals_sdk_float_to_wire(case: dict) -> None:
    assert w.decimal_to_wire(Decimal(case["input"])) == case["wire"]


def test_decimal_to_wire_refuses_to_round_or_take_floats() -> None:
    with pytest.raises(ValueError, match="more than 8 decimals"):
        w.decimal_to_wire(Decimal("0.000000001"))
    with pytest.raises(TypeError):
        w.decimal_to_wire(1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        w.decimal_to_wire(Decimal("NaN"))
    assert w.decimal_to_wire(Decimal("-0")) == "0"
    assert w.decimal_to_wire(Decimal("1E+3")) == "1000"


def test_order_builders_validate_their_inputs() -> None:
    with pytest.raises(ValueError, match="tif"):
        w.order_wire(0, True, Decimal(1), Decimal(1), tif="Day")
    with pytest.raises(ValueError, match="cloid"):
        w.order_wire(0, True, Decimal(1), Decimal(1), cloid="0x12")
    with pytest.raises(ValueError, match="cloid"):
        w.cancel_by_cloid_action([(0, "nope")])
    assert w.tif_of("post_only") == "Alo"
    assert (w.tif_of("GTC"), w.tif_of("ioc")) == ("Gtc", "Ioc")
    for unsupported in ("day", "fok"):
        with pytest.raises(ValueError, match="gtc"):
            w.tif_of(unsupported)


def test_cloid_mapping_is_stable_reversible_and_format_valid() -> None:
    assert w.cloid_for("0x" + "AB" * 16) == "0x" + "ab" * 16
    cloid = w.cloid_for("strategy-1/order 42")
    assert cloid == w.cloid_for("strategy-1/order 42") and len(cloid) == 34
    assert cloid != w.cloid_for("strategy-1/order 43")
    index = w.OrderIndex()
    assert index.register("strategy-1/order 42") == cloid
    assert index.resolve(cloid.upper(), None) == "strategy-1/order 42"
    index.bind_oid(77, "strategy-1/order 42")
    assert index.resolve(None, 77) == "strategy-1/order 42"
    assert index.resolve("0x" + "00" * 16, 78) is None
    assert index.fallback("0x" + "AA" * 16, 5) == "0x" + "aa" * 16
    assert index.fallback(None, 5) == "5"


def test_nonces_increase_even_when_the_clock_stands_still_or_steps_back() -> None:
    nonces = w.NonceSource()
    assert [nonces.next(1000), nonces.next(1000), nonces.next(999), nonces.next(2000)] == [
        1000,
        1001,
        1002,
        2000,
    ]


def test_subscription_messages() -> None:
    subs = w.market_subscriptions(["BTC"], ["trades", "quotes", "book", "funding"])
    assert [s["subscription"] for s in subs] == [
        {"type": "trades", "coin": "BTC"},
        {"type": "bbo", "coin": "BTC"},
        {"type": "l2Book", "coin": "BTC"},
        {"type": "activeAssetCtx", "coin": "BTC"},
    ]
    assert w.market_subscriptions(["ETH"], ["book"], book_source="l2")[0]["subscription"] == {
        "type": "l2",
        "c": "ETH",
    }
    with pytest.raises(ValueError):
        w.market_subscriptions(["BTC"], ["bars"])
    users = w.user_subscriptions("0x" + "AB" * 20)
    assert [u["subscription"]["type"] for u in users] == ["orderUpdates", "userFills"]
    assert users[0]["subscription"]["user"] == "0x" + "ab" * 20
    with pytest.raises(ValueError):
        w.user_subscriptions("0x12")


@pytest.mark.parametrize("symbol", ["BTC", "HYPERLIQUID:BTC", " kPEPE "])
def test_coin_of_accepts_perpetual_names(symbol: str) -> None:
    assert w.coin_of(symbol) == symbol.strip().removeprefix("HYPERLIQUID:")


@pytest.mark.parametrize("symbol", ["", "xyz:NVDA", "@107", "PURR/USDC", "BTC-PERP", "BINANCE:BTC"])
def test_coin_of_refuses_spot_and_builder_perps(symbol: str) -> None:
    with pytest.raises(ValueError, match="perpetual coin"):
        w.coin_of(symbol)


# ---------------------------------------------------------------------- tick and lot rules
@pytest.mark.parametrize(
    ("price", "sz_decimals", "valid"),
    [  # examples of https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/tick-and-lot-size
        ("1234.5", 5, True),
        ("1234.56", 5, False),  # too many significant figures
        ("123456", 5, True),  # integer prices are always allowed
        ("12345.6", 5, False),
        ("0.001234", 0, True),
        ("0.0012345", 0, False),  # more than 6 decimals
        ("0.01234", 1, True),
        ("0.012345", 1, False),  # more than 6 - szDecimals decimals
        ("47041.0", 5, True),
        ("47041.5", 5, False),
        ("1.5", 5, True),  # 6 - 5 = 1 decimal is allowed
        ("1.55", 5, False),
        ("0", 3, False),
        ("-1", 3, False),
    ],
)
def test_price_rule_of_the_documentation(price: str, sz_decimals: int, valid: bool) -> None:
    assert (w.price_error(Decimal(price), sz_decimals) is None) is valid


@pytest.mark.parametrize(
    ("size", "sz_decimals", "valid"),
    [
        ("1.001", 3, True),
        ("1.0001", 3, False),
        ("0.00001", 5, True),
        ("0", 3, False),
        ("5", 0, True),
    ],
)
def test_size_rule_of_the_documentation(size: str, sz_decimals: int, valid: bool) -> None:
    assert (w.size_error(Decimal(size), sz_decimals) is None) is valid


def test_price_ladder_is_the_same_rule_as_price_error() -> None:
    """``price_steps`` (used for MarketRules) must accept exactly what ``price_error`` accepts."""
    prices = [
        Decimal(p)
        for p in (
            "0.000001 0.000012 0.00123 0.0123 0.01234 0.012345 0.1 0.12345 0.123456 1 1.2 1.2345 "
            "1.23456 9.9999 10 10.5 12.345 12.3456 99.999 100 123.45 123.456 999.99 1000 1234.5 "
            "1234.56 9999.9 10000 12345 12345.5 99999 100000 100001 123456 1234567"
        ).split()
    ]
    for sz_decimals in range(0, 7):
        steps = w.price_steps(sz_decimals)
        for price in prices:
            tick = [t for bound, t in steps if price >= bound][-1]
            on_grid = price % tick == 0
            assert on_grid is (w.price_error(price, sz_decimals) is None), (price, sz_decimals)


def test_price_ladders_of_btc_and_a_coin_without_size_decimals() -> None:
    assert w.price_steps(5) == ((Decimal(0), Decimal("0.1")), (Decimal(10000), Decimal(1)))
    assert w.price_steps(0) == (
        (Decimal(0), Decimal("0.000001")),
        (Decimal("0.1"), Decimal("0.00001")),
        (Decimal(1), Decimal("0.0001")),
        (Decimal(10), Decimal("0.001")),
        (Decimal(100), Decimal("0.01")),
        (Decimal(1000), Decimal("0.1")),
        (Decimal(10000), Decimal(1)),
    )


# -------------------------------------------------------------------------- market decoding
def _feed(channels=w.CHANNELS, book_source="l2Book") -> w.HyperliquidFeed:
    return w.HyperliquidFeed(channels, book_source=book_source)


def _run(feed: w.HyperliquidFeed, rows, only=None):
    out, resyncs = [], 0
    for ns, message in rows:
        if only and message["channel"] not in only:
            continue
        events, resync = feed.feed(message, ns)
        out.extend(events)
        resyncs += resync
    return out, resyncs


def test_captured_l2book_decodes_to_snapshots_with_exchange_time() -> None:
    events, resyncs = _run(_feed(["book"]), market())
    books = [e for e in events if isinstance(e, BookSnapshot)]
    assert resyncs == 0 and len(books) == 2
    raw = [m["data"] for _, m in market() if m["channel"] == "l2Book"]
    first = books[0]
    assert first.instrument == "HYPERLIQUID:BTC"
    assert first.ts_event == raw[0]["time"] * NS
    assert first.ts_init > first.ts_event
    assert [books[0].sequence, books[1].sequence] == [1, 2]
    assert len(first.bids) == len(first.asks) == 20
    assert first.bids[0].price == Decimal(raw[0]["levels"][0][0]["px"])
    assert first.asks[0].size == Decimal(raw[0]["levels"][1][0]["sz"])
    assert first.bids[0].price < first.asks[0].price
    assert all(a.price > b.price for a, b in zip(first.bids, first.bids[1:], strict=False))


def test_captured_l2_diffs_rebuild_the_l2book_snapshots_exactly() -> None:
    """Replay snapshot + diffs of the ``l2`` channel; at the time of each captured ``l2Book`` push
    the rebuilt book must equal that push (observed on the public API, 2026-12-08)."""
    feed = _feed(["book"], "l2")
    pushes = {m["data"]["time"]: m["data"] for _, m in market() if m["channel"] == "l2Book"}
    checked = 0
    for ns, message in market():
        if message["channel"] != "l2":
            continue
        events, resync = feed.feed(message, ns)
        assert not resync
        data = message["data"]
        if "s" in data:
            when = data["s"]["time"]
        elif "u" in data:
            when = data["u"]["t"]
        else:
            when = json.loads(zlib.decompress(base64.b64decode(data["c"]), -15))["t"]
        if when in pushes:
            bids, asks = feed._books["BTC"]
            levels = pushes[when]["levels"]
            assert [(lv.price, lv.size) for lv in bids] == [
                (Decimal(x["px"]), Decimal(x["sz"])) for x in levels[0]
            ]
            assert [(lv.price, lv.size) for lv in asks] == [
                (Decimal(x["px"]), Decimal(x["sz"])) for x in levels[1]
            ]
            checked += 1
    assert checked == 2  # the snapshot itself and the second push


def test_l2_deltas_applied_to_the_snapshot_give_the_final_book() -> None:
    """The emitted ``BookSnapshot`` then ``BookDelta`` stream is a faithful change log."""
    events, _ = _run(_feed(["book"], "l2"), market(), only={"l2"})
    assert isinstance(events[0], BookSnapshot)
    bids = {lv.price: lv.size for lv in events[0].bids}
    asks = {lv.price: lv.size for lv in events[0].asks}
    sequences = []
    for event in events[1:]:
        assert isinstance(event, BookDelta)
        side = bids if event.side is Side.BUY else asks
        if event.size == 0:
            side.pop(event.price, None)
        else:
            side[event.price] = event.size
        sequences.append(event.sequence)
    final = _feed(["book"], "l2")
    _run(final, market(), only={"l2"})
    assert bids == {lv.price: lv.size for lv in final._books["BTC"][0]}
    assert asks == {lv.price: lv.size for lv in final._books["BTC"][1]}
    assert sequences == sorted(sequences) and sequences[0] == 2


def test_an_l2_diff_that_cannot_apply_asks_for_a_resync() -> None:
    feed = _feed(["book"], "l2")
    rows = [(ns, m) for ns, m in market() if m["channel"] == "l2"]
    feed.feed(rows[0][1], rows[0][0])  # snapshot
    bad = {
        "channel": "l2",
        "data": {"u": {"c": "BTC", "t": 1, "l": [[], []], "r": [[999], []]}},
    }
    events, resync = feed.feed(bad, 5)
    assert resync and isinstance(events[0], LogEvent) and "cannot be applied" in events[0].message
    assert feed.feed(rows[1][1], rows[1][0]) == ([], False)  # diffs wait for a new snapshot


def test_a_diff_before_any_snapshot_is_ignored() -> None:
    rows = [(ns, m) for ns, m in market() if m["channel"] == "l2"]
    assert _feed(["book"], "l2").feed(rows[1][1], rows[1][0]) == ([], False)


def test_crossed_and_unordered_books_are_refused_with_a_resync() -> None:
    _, message = next((n, m) for n, m in market() if m["channel"] == "l2Book")
    crossed = copy.deepcopy(message)
    crossed["data"]["levels"][1][0]["px"] = crossed["data"]["levels"][0][0]["px"]
    events, resync = _feed(["book"]).feed(crossed, 5)
    assert resync and "crossed" in events[0].message  # type: ignore[union-attr]
    shuffled = copy.deepcopy(message)
    shuffled["data"]["levels"][0].reverse()
    events, resync = _feed(["book"]).feed(shuffled, 5)
    assert resync and "descending" in events[0].message  # type: ignore[union-attr]


def test_a_book_older_than_the_last_one_is_dropped_not_emitted() -> None:
    rows = [(ns, m) for ns, m in market() if m["channel"] == "l2Book"]
    feed = _feed(["book"])
    assert len(feed.feed(rows[1][1], 1)[0]) == 1
    assert feed.feed(rows[0][1], 2) == ([], False)


def test_captured_bbo_decodes_to_quotes() -> None:
    events, _ = _run(_feed(["quotes"]), market())
    quotes = [e for e in events if isinstance(e, QuoteTick)]
    assert len(quotes) == 60
    raw = next(m["data"] for _, m in market() if m["channel"] == "bbo")
    first = quotes[0]
    assert first.bid == Decimal(raw["bbo"][0]["px"]) and first.ask == Decimal(raw["bbo"][1]["px"])
    assert first.ts_event == raw["time"] * NS and first.instrument == "HYPERLIQUID:BTC"


def test_bbo_with_an_empty_side_gives_none_and_zero_size() -> None:
    message = {
        "channel": "bbo",
        "data": {"coin": "BTC", "time": 5, "bbo": [None, {"px": "9", "sz": "1", "n": 1}]},
    }
    (quote,), _ = _feed(["quotes"]).feed(message, 6)
    assert quote.bid is None and quote.bid_size == 0 and quote.ask == Decimal(9)  # type: ignore[union-attr]


def test_first_trades_message_is_a_history_snapshot_and_is_skipped() -> None:
    rows = market()
    first_trades = next(m for _, m in rows if m["channel"] == "trades")
    feed = _feed(["trades"])
    events, _ = _run(feed, rows)
    ticks = [e for e in events if isinstance(e, TradeTick)]
    later = sum(len(m["data"]) for _, m in rows if m["channel"] == "trades") - len(
        first_trades["data"]
    )
    assert len(ticks) == later and later > 0
    skipped = {f"{t['time']}:{t['tid']}" for t in first_trades["data"]}
    assert not skipped & {t.trade_id for t in ticks}


def test_after_a_reconnect_only_unseen_snapshot_trades_are_emitted() -> None:
    rows = market()
    ack = next(
        m
        for _, m in rows
        if m["channel"] == "subscriptionResponse" and m["data"]["subscription"]["type"] == "trades"
    )
    trades = [m for _, m in rows if m["channel"] == "trades"]
    feed = _feed(["trades"])
    feed.feed(ack, 1)
    assert feed.feed(trades[0], 2) == ([], False)  # history on the first connection
    for message in trades[1:]:
        feed.feed(message, 3)
    feed.reset()
    feed.feed(ack, 4)
    replay = copy.deepcopy(trades[0])
    fresh = copy.deepcopy(trades[1]["data"][0])
    fresh["tid"] += 10**6  # a trade that happened while the connection was down
    replay["data"].append(fresh)
    events, _ = feed.feed(replay, 5)
    assert [e.trade_id for e in events] == [f"{fresh['time']}:{fresh['tid']}"]  # type: ignore[union-attr]


def test_trade_fields_and_taker_side() -> None:
    row = next(m for _, m in market() if m["channel"] == "trades")["data"][0]
    feed = _feed(["trades"])
    feed.reset()  # a reconnect: take the snapshot too
    feed.feed(
        {
            "channel": "subscriptionResponse",
            "data": {"subscription": {"type": "trades", "coin": "BTC"}},
        },
        1,
    )
    events, _ = feed.feed(
        {"channel": "trades", "data": [row, {**row, "side": "A", "tid": row["tid"] + 1}]}, 9
    )
    buy, sell = events
    assert (buy.aggressor, sell.aggressor) == (Side.BUY, Side.SELL)  # type: ignore[union-attr]
    assert buy.price == Decimal(row["px"]) and buy.size == Decimal(row["sz"])  # type: ignore[union-attr]
    assert buy.ts_event == row["time"] * NS and buy.ts_init == 9  # type: ignore[union-attr]


def test_asset_context_becomes_an_hourly_funding_event_only_when_it_changes() -> None:
    events, _ = _run(_feed(["funding"]), market())
    assert events and all(isinstance(e, FundingEvent) for e in events)
    raw = [m["data"]["ctx"] for _, m in market() if m["channel"] == "activeAssetCtx"]
    first = events[0]
    assert first.rate == Decimal(raw[0]["funding"])
    assert first.mark_price == Decimal(raw[0]["markPx"])
    assert first.index_price == Decimal(raw[0]["oraclePx"])
    assert first.open_interest == Decimal(raw[0]["openInterest"])
    assert first.interval_ns == 3_600_000_000_000 and first.settled is False
    assert first.ts_event == first.ts_init  # the message carries no exchange time
    assert first.next_funding_ns % 3_600_000_000_000 == 0
    assert 0 < first.next_funding_ns - first.ts_init <= 3_600_000_000_000
    keys = [(e.rate, e.mark_price, e.index_price, e.open_interest) for e in events]
    assert all(a != b for a, b in zip(keys, keys[1:], strict=False))
    assert len(events) < len(raw)  # unchanged contexts were not repeated


def test_next_funding_is_the_next_utc_hour() -> None:
    hour = 3_600_000_000_000
    assert w.next_funding_ns(5 * hour) == 6 * hour
    assert w.next_funding_ns(5 * hour + 1) == 6 * hour
    assert w.next_funding_ns(6 * hour - 1) == 6 * hour


def test_a_spot_context_without_funding_is_ignored() -> None:
    message = {"channel": "activeAssetCtx", "data": {"coin": "@107", "ctx": {"markPx": "1"}}}
    assert _feed(["funding"]).feed(message, 1) == ([], False)


def test_unsubscribed_channels_and_control_messages_produce_nothing() -> None:
    feed = _feed(["quotes"])
    rows = [(n, m) for n, m in market() if m["channel"] != "bbo"]
    events, resyncs = _run(feed, rows)
    assert events == [] and resyncs == 0


@pytest.mark.parametrize(
    "message",
    [
        {"channel": "l2Book", "data": {"coin": "BTC"}},
        {"channel": "bbo", "data": {"coin": "BTC", "time": 1}},
        {
            "channel": "trades",
            "data": [{"coin": "BTC", "side": "X", "px": "1", "sz": "1", "time": 1, "tid": 1}],
        },
        {
            "channel": "activeAssetCtx",
            "data": {
                "coin": "BTC",
                "ctx": {"funding": "x", "markPx": "1", "oraclePx": "1", "openInterest": "1"},
            },
        },
        {"channel": "error", "data": "Invalid subscription"},
    ],
)
def test_malformed_or_refused_messages_raise_wire_error(message: dict) -> None:
    feed = _feed()
    feed.feed(
        {
            "channel": "subscriptionResponse",
            "data": {"subscription": {"type": "trades", "coin": "BTC"}},
        },
        1,
    )
    with pytest.raises(w.WireError):
        feed.feed(message, 2)


def test_feed_rejects_unknown_channels_and_book_sources() -> None:
    with pytest.raises(ValueError):
        w.HyperliquidFeed(["bars"])
    with pytest.raises(ValueError):
        w.HyperliquidFeed(["book"], book_source="l3")


# ---------------------------------------------------------------------------- info decoders
def test_meta_gives_asset_ids_in_universe_order() -> None:
    assets = w.parse_meta(INFO["meta"])
    assert (assets["BTC"].asset, assets["BTC"].sz_decimals) == (0, 5)
    assert (assets["ETH"].asset, assets["ETH"].sz_decimals) == (1, 4)
    assert list(assets).index("ATOM") == assets["ATOM"].asset == 2
    with pytest.raises(w.WireError):
        w.parse_meta({"nope": []})


def test_meta_marks_delisted_assets() -> None:
    meta = {"universe": [{"name": "AI", "szDecimals": 0, "maxLeverage": 3, "isDelisted": True}]}
    assert w.parse_meta(meta)["AI"].delisted is True


def test_rest_book_snapshot() -> None:
    book = w.decode_book(INFO["l2Book"], 5)
    assert book.instrument == "HYPERLIQUID:BTC" and len(book.bids) == 20
    assert book.ts_event == INFO["l2Book"]["time"] * NS
    crossed = copy.deepcopy(INFO["l2Book"])
    crossed["levels"][1][0]["px"] = "1"
    with pytest.raises(w.WireError, match="crossed"):
        w.decode_book(crossed, 5)


def test_candles_close_one_millisecond_after_t() -> None:
    candles = w.decode_candles(INFO["candleSnapshot"])
    first, raw = candles[0], INFO["candleSnapshot"][0]
    assert first.open_ms == raw["t"] and first.close_ms == raw["T"] + 1
    assert (first.close_ms - first.open_ms) == 60_000
    assert first.high >= max(first.open, first.close) and first.low <= min(first.open, first.close)
    with pytest.raises(w.WireError):
        w.decode_candles([{"t": 1}])


def test_funding_history_is_settled_hourly_events() -> None:
    events = w.decode_funding_history("BTC", INFO["fundingHistory"], 99)
    assert len(events) == len(INFO["fundingHistory"]) >= 6
    assert all(e.settled and e.interval_ns == 3_600_000_000_000 and e.ts_init == 99 for e in events)
    assert events[0].rate == Decimal(INFO["fundingHistory"][0]["fundingRate"])
    assert events[0].ts_event == INFO["fundingHistory"][0]["time"] * NS
    assert events[0].mark_price is None and events[0].instrument == "HYPERLIQUID:BTC"


def test_account_and_positions_from_clearinghouse_state() -> None:
    state = INFO["clearinghouseState"]
    account = w.decode_account(state, 7)
    equity = Decimal(state["marginSummary"]["accountValue"])
    upnl = sum(Decimal(p["position"]["unrealizedPnl"]) for p in state["assetPositions"])
    assert account.currency == "USDC" and account.equity == equity
    assert account.cash == equity - upnl
    assert account.buying_power == Decimal(state["withdrawable"])
    assert account.margin_used == Decimal(state["marginSummary"]["totalMarginUsed"])
    (position,) = w.decode_positions(state, 7)
    raw = state["assetPositions"][0]["position"]
    assert position.instrument == "HYPERLIQUID:BTC" and position.quantity == Decimal(raw["szi"])
    assert position.quantity < 0  # a short is negative
    assert (
        position.average_price == Decimal(raw["entryPx"]) and position.settled == position.quantity
    )


def test_flat_positions_are_not_reported() -> None:
    state = copy.deepcopy(INFO["clearinghouseState"])
    state["assetPositions"][0]["position"]["szi"] = "0.0"
    assert w.decode_positions(state, 1) == []


def test_open_orders_keep_cloid_remaining_size_and_side() -> None:
    index = w.OrderIndex()
    (event,) = w.decode_open_orders(INFO["frontendOpenOrders"], 5, index)
    raw = INFO["frontendOpenOrders"][0]
    assert event.state is OrderState.ACCEPTED and event.side is Side.SELL  # "A" is the ask side
    assert event.client_order_id == raw["cloid"] and event.venue_order_id == str(raw["oid"])
    assert event.quantity == Decimal(raw["origSz"]) and event.filled == 0
    assert event.price == Decimal(raw["limitPx"]) and event.order_type == "limit"
    part = copy.deepcopy(INFO["frontendOpenOrders"])
    part[0]["sz"] = "0.0001"
    (event,) = w.decode_open_orders(part, 5, index)
    assert event.state is OrderState.PARTIALLY_FILLED
    assert event.filled == Decimal(raw["origSz"]) - Decimal("0.0001")


def test_order_status_response_decodes_like_an_order_update() -> None:
    reply = INFO["orderStatus_oid"]
    event = w.decode_order_update(reply["order"], 5, w.OrderIndex())
    assert isinstance(event, OrderEvent) and event.state is OrderState.FILLED
    assert event.filled == event.quantity  # sz 0.0 left of origSz
    assert event.ts_event == reply["order"]["statusTimestamp"] * NS
    assert INFO["orderStatus_unknown"] == {"status": "unknownOid"}


# ------------------------------------------------------------------------------ user stream
def _user_rows(channel: str):
    return [(ns, m) for ns, m in user() if m["channel"] == channel]


def test_captured_order_updates_map_every_documented_status() -> None:
    index = w.OrderIndex()
    feed = w.HyperliquidUserFeed(index)
    states: dict[str, OrderState] = {}
    for ns, message in _user_rows("orderUpdates"):
        events = feed.feed(message, ns)
        items = message["data"]
        assert len(events) == len(items)
        for item, event in zip(items, events, strict=True):
            assert isinstance(event, OrderEvent)
            states.setdefault(item["status"], event.state)
            assert event.quantity == Decimal(item["order"]["origSz"])
            assert event.filled == Decimal(item["order"]["origSz"]) - Decimal(item["order"]["sz"])
            assert event.venue_order_id == str(item["order"]["oid"])
            assert event.client_order_id == item["order"]["cloid"]
    assert states["open"] is OrderState.ACCEPTED
    assert states["filled"] is OrderState.FILLED
    assert states["canceled"] is OrderState.CANCELED
    assert states["badAloPxRejected"] is OrderState.REJECTED
    assert states["iocCancelRejected"] is OrderState.REJECTED
    assert states["perpMarginRejected"] is OrderState.REJECTED


@pytest.mark.parametrize(
    ("status", "state"),
    [  # the orderStatus table of .../for-developers/api/info-endpoint
        ("open", OrderState.ACCEPTED),
        ("filled", OrderState.FILLED),
        ("canceled", OrderState.CANCELED),
        ("triggered", OrderState.TRIGGERED),
        ("rejected", OrderState.REJECTED),
        ("marginCanceled", OrderState.CANCELED),
        ("vaultWithdrawalCanceled", OrderState.CANCELED),
        ("openInterestCapCanceled", OrderState.CANCELED),
        ("selfTradeCanceled", OrderState.CANCELED),
        ("reduceOnlyCanceled", OrderState.CANCELED),
        ("siblingFilledCanceled", OrderState.CANCELED),
        ("delistedCanceled", OrderState.CANCELED),
        ("liquidatedCanceled", OrderState.CANCELED),
        ("scheduledCancel", OrderState.CANCELED),
        ("tickRejected", OrderState.REJECTED),
        ("minTradeNtlRejected", OrderState.REJECTED),
        ("reduceOnlyRejected", OrderState.REJECTED),
        ("marketOrderNoLiquidityRejected", OrderState.REJECTED),
        ("positionIncreaseAtOpenInterestCapRejected", OrderState.REJECTED),
        ("oracleRejected", OrderState.REJECTED),
        ("perpMaxPositionRejected", OrderState.REJECTED),
    ],
)
def test_documented_order_status_strings(status: str, state: OrderState) -> None:
    assert w.order_state(status, Decimal(1), Decimal(1)) is state


def test_a_partially_filled_open_order_and_an_unknown_status() -> None:
    assert w.order_state("open", Decimal("0.5"), Decimal(1)) is OrderState.PARTIALLY_FILLED
    assert w.order_state("somethingNew", Decimal(1), Decimal(1)) is None
    item = copy.deepcopy(_user_rows("orderUpdates")[0][1]["data"][0])
    item["status"] = "somethingNew"
    event = w.decode_order_update(item, 5, w.OrderIndex())
    assert isinstance(event, LogEvent) and "somethingNew" in event.message


def test_post_only_and_self_trade_statuses_are_the_orders_own_answers() -> None:
    item = copy.deepcopy(_user_rows("orderUpdates")[0][1]["data"][0])
    codes = {}
    for status in ("badAloPxRejected", "selfTradeCanceled", "iocCancelRejected", "marginCanceled"):
        event = w.decode_order_update({**item, "status": status}, 5, w.OrderIndex())
        assert isinstance(event, OrderEvent)
        codes[status] = event.reason_code
    assert codes == {"badAloPxRejected": "would_take", "selfTradeCanceled": "self_trade",
                     "iocCancelRejected": "", "marginCanceled": ""}  # fmt: skip


def test_user_fills_snapshot_is_history_on_first_connect_and_gap_fill_after_reconnect() -> None:
    snapshot = next(m for _, m in user() if m["channel"] == "userFills")
    assert snapshot["data"]["isSnapshot"] is True
    feed = w.HyperliquidUserFeed(w.OrderIndex())
    assert feed.feed(snapshot, 1) == []  # first connection: history, not new fills
    feed.reset()
    fresh = copy.deepcopy(snapshot)
    extra = copy.deepcopy(fresh["data"]["fills"][0])
    extra["tid"] += 1
    fresh["data"]["fills"].append(extra)
    events = feed.feed(fresh, 2)  # after a reconnect: only what was not seen
    assert [e.trade_id for e in events] == [str(extra["tid"])]  # type: ignore[union-attr]


def test_streaming_fill_carries_exchange_fee_sign_and_liquidity() -> None:
    snapshot = next(m for _, m in user() if m["channel"] == "userFills")
    maker = next(f for f in snapshot["data"]["fills"] if not f["crossed"])
    taker = {**maker, "crossed": True, "fee": "0.0075", "tid": maker["tid"] + 1}
    feed = w.HyperliquidUserFeed(w.OrderIndex())
    message = {
        "channel": "userFills",
        "data": {"isSnapshot": False, "user": "0x1", "fills": [maker, taker]},
    }
    got_maker, got_taker = feed.feed(message, 5)
    assert isinstance(got_maker, FillEvent) and isinstance(got_taker, FillEvent)
    assert got_maker.liquidity == "maker" and got_maker.fee == Decimal(maker["fee"])
    assert got_maker.fee < 0  # the captured maker fill earned a rebate
    assert got_taker.liquidity == "taker" and got_taker.fee == Decimal("0.0075")
    assert got_maker.price == Decimal(maker["px"]) and got_maker.quantity == Decimal(maker["sz"])
    assert got_maker.side is (Side.BUY if maker["side"] == "B" else Side.SELL)
    assert got_maker.client_order_id == maker["cloid"]  # the stream carries cloid (observed)
    assert feed.feed(message, 6) == []  # replayed tids are dropped


def test_a_fill_without_a_known_order_waits_for_its_oid_then_falls_back() -> None:
    index = w.OrderIndex()
    feed = w.HyperliquidUserFeed(index)
    fill = {
        "coin": "BTC",
        "px": "100",
        "sz": "1",
        "side": "B",
        "time": 1000,
        "oid": 55,
        "crossed": True,
        "fee": "0.04",
        "tid": 1,
    }  # fmt: skip  (no cloid)
    message = {
        "channel": "userFills",
        "data": {"isSnapshot": False, "user": "0x1", "fills": [fill]},
    }
    assert feed.feed(message, 10) == []  # parked: the order response has not told us the oid yet
    (event,) = feed.bind(55, "my-order")
    assert event.client_order_id == "my-order" and event.ts_init == 10  # type: ignore[union-attr]
    assert feed.bind(55, "my-order") == []  # released once
    # a fill nobody claims is released under its oid, with a warning
    other = {**fill, "oid": 56, "tid": 2}
    feed.feed(
        {"channel": "userFills", "data": {"isSnapshot": False, "user": "0x1", "fills": [other]}}, 20
    )
    assert feed.expire(25, 10) == []
    log, released = feed.expire(40, 10)
    assert isinstance(log, LogEvent) and released.client_order_id == "56"  # type: ignore[union-attr]


def test_order_update_binds_the_oid_for_later_fills() -> None:
    index = w.OrderIndex()
    cloid = index.register("client-1")
    feed = w.HyperliquidUserFeed(index)
    update = {
        "channel": "orderUpdates",
        "data": [
            {
                "order": {"coin": "BTC", "side": "B", "limitPx": "1", "sz": "1", "oid": 9,
                          "timestamp": 1, "origSz": "1", "cloid": cloid},
                "status": "open",
                "statusTimestamp": 2,
            }
        ],
    }  # fmt: skip
    (event,) = feed.feed(update, 3)
    assert event.client_order_id == "client-1"  # type: ignore[union-attr]
    fill = {
        "coin": "BTC",
        "px": "1",
        "sz": "1",
        "side": "B",
        "time": 4,
        "oid": 9,
        "crossed": False,
        "fee": "0",
        "tid": 3,
    }  # fmt: skip  (the fill has no cloid)
    (got,) = feed.feed(
        {"channel": "userFills", "data": {"isSnapshot": False, "user": "0x1", "fills": [fill]}}, 5
    )
    assert got.client_order_id == "client-1"  # type: ignore[union-attr]


# ------------------------------------------------------------------------ exchange responses
def _ok(kind: str, statuses: list) -> dict:
    return {"status": "ok", "response": {"type": kind, "data": {"statuses": statuses}}}


def test_order_response_shapes_of_the_documentation() -> None:
    results = w.parse_order_response(
        _ok(
            "order",
            [
                {"resting": {"oid": 77738308}},
                {"filled": {"totalSz": "0.02", "avgPx": "1891.4", "oid": 77747314}},
                {"error": "Order must have minimum value of $10."},
                "waitingForTrigger",
            ],
        ),
        4,
    )
    assert [r.kind for r in results] == ["resting", "filled", "error", "waiting"]
    assert results[0].oid == 77738308
    assert (results[1].total_size, results[1].average_price) == (Decimal("0.02"), Decimal("1891.4"))
    assert results[2].error == "Order must have minimum value of $10."


def test_order_response_must_match_the_batch_and_be_ok() -> None:
    with pytest.raises(w.WireError, match="1 statuses for 2"):
        w.parse_order_response(_ok("order", [{"resting": {"oid": 1}}]), 2)
    with pytest.raises(w.WireError, match="refused"):
        w.parse_order_response({"status": "err", "response": "bad signature"}, 1)
    with pytest.raises(w.WireError):
        w.parse_order_response(_ok("cancel", ["success"]), 1)
    with pytest.raises(w.WireError, match="unknown order status"):
        w.parse_order_response(_ok("order", [{"mystery": 1}]), 1)


def test_cancel_response_shapes_of_the_documentation() -> None:
    reply = _ok(
        "cancel", ["success", {"error": "Order was never placed, already canceled, or filled."}]
    )
    assert w.parse_cancel_response(reply, 2) == [
        "",
        "Order was never placed, already canceled, or filled.",
    ]


def test_selftest_of_the_core_is_clean() -> None:
    assert w.selftest() == []
    assert CAPTURE_DATE == "2026-12-08"
