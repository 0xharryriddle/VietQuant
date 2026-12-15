"""TradingView-style webhook intake: authentication, replay protection, validation and the
hand-off to the node's normal risk checks."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal as D

import pytest

from vietquant.core.domain import Bar, Instrument, to_ns
from vietquant.runtime.kernel import Runtime
from vietquant.runtime.replay import bar_events
from vietquant.runtime.risk import RiskConfig
from vietquant.runtime.rules import rules_from_instrument
from vietquant.runtime.venues.sim import SimulatedVenue
from vietquant.runtime.webhook import (
    WebhookError,
    WebhookIntake,
    WebhookStrategy,
    sign,
)

SECRET = "correct horse battery staple"
NS = 1_000_000_000
T0 = 1_767_225_600  # 2026-01-01T00:00:00Z in seconds
NOW = T0 * NS


def body(**fields) -> bytes:
    alert = {"symbol": "AAA", "side": "buy", "qty": "100", "ts": T0, "id": "a1"}
    alert.update(fields)
    return json.dumps({k: v for k, v in alert.items() if v is not None}).encode()


def check(intake: WebhookIntake, raw: bytes, *, signed: bool = True, now: int = NOW):
    return intake.check(raw, sign(SECRET, raw) if signed else None, now_ns=now)


def refusal(intake: WebhookIntake, raw: bytes, **kw) -> WebhookError:
    with pytest.raises(WebhookError) as info:
        check(intake, raw, **kw)
    return info.value


# -- authentication ------------------------------------------------------------------------


def test_hmac_alert_is_accepted_and_parsed() -> None:
    intake = WebhookIntake(SECRET)
    alert = check(intake, body(type="limit", price="101.5", tag="x"))
    assert (alert.symbol, alert.side.value, alert.quantity) == ("AAA", "buy", D(100))
    assert alert.order_type == "limit" and alert.price == D("101.5") and alert.tag == "x"
    assert alert.ts_ns == NOW and alert.key == "a1"


def test_signature_must_match_the_exact_body() -> None:
    intake = WebhookIntake(SECRET)
    raw = body()
    good = sign(SECRET, raw)
    assert intake.check(raw, "sha256=" + good.upper(), now_ns=NOW).key == "a1"
    assert refusal(intake, body(qty="101"), signed=False).code == "missing_signature"
    tampered = body(id="a2", qty="1000")
    err = None
    with pytest.raises(WebhookError) as info:
        intake.check(tampered, good, now_ns=NOW)  # signature of another body
    err = info.value
    assert (err.status, err.code) == (401, "bad_signature")
    with pytest.raises(WebhookError) as info:
        intake.check(raw, sign("another secret value!!", raw), now_ns=NOW)
    assert info.value.code == "bad_signature"


def test_shared_secret_mode() -> None:
    intake = WebhookIntake(SECRET, mode="secret")
    raw = body(secret=SECRET)
    assert intake.check(raw, now_ns=NOW).key == "a1"
    assert SECRET not in str(WebhookError(401, "bad_secret", "x"))
    for payload in (body(id="b", secret="wrong wrong wrong wrong"), body(id="c")):
        with pytest.raises(WebhookError) as info:
            intake.check(payload, now_ns=NOW)
        assert (info.value.status, info.value.code) == (401, "bad_secret")


def test_errors_never_echo_the_secret() -> None:
    intake = WebhookIntake(SECRET, mode="secret")
    with pytest.raises(WebhookError) as info:
        intake.check(body(secret=SECRET, qty="-1"), now_ns=NOW)
    assert SECRET not in info.value.message


def test_secret_must_be_long_enough() -> None:
    with pytest.raises(ValueError, match="at least 16"):
        WebhookIntake("short")


# -- replay protection and idempotency -----------------------------------------------------


def test_duplicate_alert_is_refused() -> None:
    intake = WebhookIntake(SECRET)
    raw = body()
    check(intake, raw)
    err = refusal(intake, raw)
    assert (err.status, err.code) == (409, "duplicate")
    # a different alert with the same idempotency key is the same alert
    assert refusal(intake, body(qty="200")).code == "duplicate"
    # a fresh key passes
    assert check(intake, body(id="a2")).key == "a2"


def test_key_defaults_to_the_body_hash() -> None:
    intake = WebhookIntake(SECRET)
    raw = body(id=None)
    first = check(intake, raw)
    assert len(first.key) == 64
    assert refusal(intake, raw).code == "duplicate"


def test_timestamp_window_rejects_old_and_future_alerts() -> None:
    intake = WebhookIntake(SECRET, window_s=60)
    assert check(intake, body(id="ok1", ts=T0 + 59)).key == "ok1"
    old = refusal(intake, body(id="old", ts=T0 - 61))
    assert (old.status, old.code) == (409, "stale_timestamp")
    assert refusal(intake, body(id="fut", ts=T0 + 61)).code == "stale_timestamp"
    assert refusal(intake, body(id="none", ts=None)).code == "missing_timestamp"


@pytest.mark.parametrize(
    "ts",
    [
        T0,
        T0 * 1000,
        T0 * 10**6,
        T0 * 10**9,
        str(T0),
        "2026-01-01T00:00:00Z",
        "2026-01-01T07:00:00+07:00",
    ],
)
def test_timestamp_formats(ts) -> None:
    alert = check(WebhookIntake(SECRET), body(ts=ts))
    assert alert.ts_ns == NOW


@pytest.mark.parametrize("ts", ["2026-01-01T00:00:00", "yesterday", True, -5])
def test_bad_timestamps(ts) -> None:
    assert refusal(WebhookIntake(SECRET), body(ts=ts)).code == "bad_timestamp"


def test_keys_expire_with_the_window_and_the_store_is_bounded() -> None:
    intake = WebhookIntake(SECRET, window_s=60, max_keys=2)
    check(intake, body(id="k1"))
    check(intake, body(id="k2"))
    full = refusal(intake, body(id="k3"))
    assert (full.status, full.code) == (503, "store_full")  # never forgets a live key
    later = NOW + 61 * NS
    assert check(intake, body(id="k3", ts=T0 + 61), now=later).key == "k3"
    assert len(intake._keys) == 1  # k1 and k2 expired


def test_a_refused_alert_does_not_consume_its_key() -> None:
    intake = WebhookIntake(SECRET, max_qty=50)
    assert refusal(intake, body()).code == "qty_too_large"
    assert check(intake, body(qty="50")).quantity == D(50)


# -- gates ---------------------------------------------------------------------------------


def test_rate_limit_counts_authenticated_requests() -> None:
    intake = WebhookIntake(SECRET, rate_limit=(3, 60))
    for i in range(3):
        check(intake, body(id=f"r{i}"))
    err = refusal(intake, body(id="r3"))
    assert (err.status, err.code) == (429, "rate_limited")
    # bad signatures are refused before they can use up the allowance
    with pytest.raises(WebhookError) as info:
        intake.check(body(id="x"), "00", now_ns=NOW)
    assert info.value.code == "bad_signature"
    assert check(intake, body(id="r4", ts=T0 + 61), now=NOW + 61 * NS).key == "r4"


def test_symbol_and_size_caps() -> None:
    intake = WebhookIntake(
        SECRET, allow_symbols={"AAA", "HOSE:BBB"}, max_qty=500, max_target_percent=20
    )
    assert check(intake, body(id="s1")).symbol == "AAA"
    assert check(intake, body(id="s2", symbol="BBB")).symbol == "BBB"
    forbidden = refusal(intake, body(id="s3", symbol="CCC"))
    assert (forbidden.status, forbidden.code) == (403, "symbol_not_allowed")
    assert refusal(intake, body(id="s4", qty="501")).code == "qty_too_large"
    assert refusal(intake, body(id="s5", qty=None, target_percent="25")).code == "target_too_large"
    negative = body(id="s6", qty=None, side=None, target_percent="-20")
    assert check(intake, negative).target_percent == D(-20)


@pytest.mark.parametrize(
    ("fields", "code"),
    [
        ({"qty": None}, "bad_size"),
        ({"target_percent": "5"}, "bad_size"),
        ({"side": "hold"}, "bad_side"),
        ({"side": None}, "bad_side"),
        ({"qty": "0"}, "bad_qty"),
        ({"qty": "abc"}, "bad_qty"),
        ({"qty": 1.5e400}, "bad_qty"),
        ({"type": "stop"}, "bad_type"),
        ({"type": "limit"}, "bad_price"),
        ({"price": "-1"}, "bad_price"),
        ({"symbol": ""}, "bad_symbol"),
        ({"id": "has space"}, "bad_id"),
        ({"leverage": 5}, "unknown_field"),
    ],
)
def test_validation_errors(fields: dict, code: str) -> None:
    err = refusal(WebhookIntake(SECRET), body(**fields))
    assert err.code == code
    assert err.status in (400, 422)


def test_malformed_and_oversized_bodies() -> None:
    intake = WebhookIntake(SECRET, max_body_bytes=200)
    for raw, code in (
        (b"not json", "bad_json"),
        (b"[1]", "bad_json"),
        (b"x" * 201, "body_too_large"),
    ):
        with pytest.raises(WebhookError) as info:
            intake.check(raw, sign(SECRET, raw), now_ns=NOW)
        assert info.value.code == code


def test_float_quantities_keep_exact_decimals() -> None:
    raw = b'{"symbol":"AAA","side":"buy","qty":0.1,"ts":%d,"id":"f1"}' % T0
    assert WebhookIntake(SECRET).check(raw, sign(SECRET, raw), now_ns=NOW).quantity == D("0.1")


def test_stats_count_outcomes() -> None:
    intake = WebhookIntake(SECRET)
    raw = body()
    check(intake, raw)
    refusal(intake, raw)
    assert intake.stats == {"accepted": 1, "duplicate": 1}


# -- strategy: alerts become orders through the node's risk checks --------------------------

INSTR = Instrument("AAA", tick_size=D("0.01"), lot_size=D(100))
ID = "SIM:AAA"


def day_ns(i: int) -> int:
    return to_ns(datetime.combine(date(2026, 1, 1) + timedelta(days=i), time(0), tzinfo=UTC))


def market(n: int = 6, price: int = 100) -> list:
    bars = [
        Bar("AAA", day_ns(i), D(price), D(price + 1), D(price - 1), D(price), D(10**6))
        for i in range(n)
    ]
    return list(bar_events(bars))


def make_runtime(risk: RiskConfig | None = None, **kw) -> tuple[Runtime, WebhookStrategy]:
    rules = {ID: rules_from_instrument("SIM", INSTR, currency="USD")}
    rt = Runtime(
        rules=rules,
        venue=SimulatedVenue(rules.__getitem__, max_leverage=D(5)),
        initial_cash=D(100_000),
        risk=risk,
    )
    strategy = WebhookStrategy(None, [ID], secret=SECRET, venue="SIM", **kw)
    rt.add_strategy(strategy)
    return rt, strategy


def feed(rt: Runtime, events: list, after_first=None) -> None:
    rt.start(events[0].ts_init)
    for i, event in enumerate(events):
        rt.process([event])
        if i == 0 and after_first is not None:
            after_first(event.ts_init)
    rt.stop()


def post(strategy: WebhookStrategy, now_ns: int, **fields):
    alert = {"symbol": "AAA", "ts": now_ns // NS, **fields}
    raw = json.dumps(alert).encode()
    return strategy.ingest(raw, sign(SECRET, raw), now_ns=now_ns)


def test_alert_becomes_a_filled_order() -> None:
    rt, strategy = make_runtime()
    answers = []

    def alert(ts: int) -> None:
        answers.append(post(strategy, ts, side="buy", qty="300", id="o1"))
        answers.append(post(strategy, ts, side="buy", qty="300", id="o1"))  # replay

    feed(rt, market(), alert)
    assert [a.code for a in answers] == ["accepted", "duplicate"]
    assert answers[0].accepted and answers[0].key == "o1"
    assert rt.accounting.quantity(ID) == D(300)
    (record,) = strategy.records
    assert record.outcome == "order" and record.order_id
    order = rt.oms.get(record.order_id)
    assert order.tags["source"] == "webhook" and order.tags["alert"] == "o1"


def test_target_percent_is_sized_from_equity() -> None:
    rt, strategy = make_runtime()
    feed(rt, market(), lambda ts: post(strategy, ts, target_percent="50", id="t1"))
    # 50% of 100 000 at 100 = 500 shares (lot 100)
    assert rt.accounting.quantity(ID) == D(500)

    rt2, strategy2 = make_runtime()

    def flip(ts: int) -> None:
        post(strategy2, ts, target_percent="50", id="t1")

    def trim(ts: int) -> None:
        post(strategy2, ts, side="sell", target_percent="20", id="t2")  # -> short 200

    events = market(8)
    rt2.start(events[0].ts_init)
    for i, event in enumerate(events):
        rt2.process([event])
        if i == 0:
            flip(event.ts_init)
        if i == 3:
            trim(event.ts_init)
    rt2.stop()
    assert rt2.accounting.quantity(ID) == D(-200)


def test_met_target_sends_nothing() -> None:
    rt, strategy = make_runtime()
    events = market(8)
    rt.start(events[0].ts_init)
    for i, event in enumerate(events):
        rt.process([event])
        if i == 0:
            post(strategy, event.ts_init, target_percent="50", id="t1")
        if i == 3:
            post(strategy, event.ts_init, target_percent="50", id="t2")
    rt.stop()
    outcomes = [r.outcome for r in strategy.records]
    assert outcomes == ["order", "no_change"]
    assert rt.accounting.quantity(ID) == D(500)


def test_risk_checks_still_apply_to_alerts() -> None:
    rt, strategy = make_runtime(risk=RiskConfig(max_order_notional=D(10_000)))
    feed(rt, market(), lambda ts: post(strategy, ts, side="buy", qty="500", id="big"))
    (record,) = strategy.records
    order = rt.oms.get(record.order_id)
    assert order.state.value == "rejected"
    assert "max_order_notional" in order.reason
    assert rt.accounting.quantity(ID) == D(0)


def test_kill_switch_blocks_alert_orders() -> None:
    rt, strategy = make_runtime()

    def alert(ts: int) -> None:
        rt.kill_switch("test")
        post(strategy, ts, side="buy", qty="100", id="k1")

    feed(rt, market(), alert)
    (record,) = strategy.records
    assert rt.oms.get(record.order_id).state.value == "rejected"
    assert rt.accounting.quantity(ID) == D(0)


def test_on_alert_receives_a_signal_instead_of_an_order() -> None:
    seen = []
    rt, strategy = make_runtime(
        on_alert=lambda alert, instrument: seen.append((alert.key, instrument))
    )
    feed(rt, market(), lambda ts: post(strategy, ts, side="sell", qty="100", id="sig"))
    assert seen == [("sig", ID)]
    assert [r.outcome for r in strategy.records] == ["signal"]
    assert rt.accounting.quantity(ID) == D(0)


def test_unknown_instrument_and_cap_at_dispatch() -> None:
    rt, strategy = make_runtime(max_qty=200)
    answers = []

    def alert(ts: int) -> None:
        answers.append(post(strategy, ts, side="buy", qty="100", id="x1", symbol="ZZZ"))
        answers.append(post(strategy, ts, target_percent="50", id="x2"))  # sizes to 500 > 200

    feed(rt, market(), alert)
    assert answers[0].accepted  # intake cannot know ZZZ has no rules; dispatch refuses it
    outcomes = {r.alert.key: r for r in strategy.records}
    assert outcomes["x1"].outcome == "refused" and "no market rules" in outcomes["x1"].reason
    assert outcomes["x2"].outcome == "refused" and "max_qty" in outcomes["x2"].reason
    assert rt.accounting.quantity(ID) == D(0)


def test_symbol_resolution_needs_a_venue_or_a_unique_instrument() -> None:
    rules = {ID: rules_from_instrument("SIM", INSTR, currency="USD")}
    rt = Runtime(rules=rules, venue=SimulatedVenue(rules.__getitem__), initial_cash=D(100_000))
    by_instruments = WebhookStrategy(None, [ID], secret=SECRET)
    unresolved = WebhookStrategy("w2", [], secret=SECRET)
    rt.add_strategy(by_instruments)
    rt.add_strategy(unresolved)
    raw = body()
    assert by_instruments.ingest(raw, sign(SECRET, raw), now_ns=NOW).accepted
    raw2 = body(id="a9")
    answer = unresolved.ingest(raw2, sign(SECRET, raw2), now_ns=NOW)
    assert (answer.status, answer.code) == (422, "unknown_symbol")
    assert answer.to_dict()["code"] == "unknown_symbol"


def test_strategy_constructor_checks_the_secret_source(monkeypatch) -> None:
    with pytest.raises(ValueError, match="exactly one of secret and secret_env"):
        WebhookStrategy(None, [ID])
    with pytest.raises(ValueError, match="VQ_NO_SUCH_SECRET"):
        WebhookStrategy(None, [ID], secret_env="VQ_NO_SUCH_SECRET")
    monkeypatch.setenv("VQ_TEST_WEBHOOK_SECRET", SECRET)
    strategy = WebhookStrategy(None, [ID], secret_env="VQ_TEST_WEBHOOK_SECRET", venue="SIM")
    raw = body()
    assert strategy.ingest(raw, sign(SECRET, raw), now_ns=NOW).accepted


def test_instrument_id_allow_list_is_checked_after_the_venue_is_resolved() -> None:
    rt, strategy = make_runtime(allow_symbols=["HOSE:AAA"])
    raw = body()
    answer = strategy.ingest(raw, sign(SECRET, raw), now_ns=NOW)
    assert (answer.status, answer.code) == (403, "symbol_not_allowed")  # SIM:AAA is not HOSE:AAA
    ok_rt, ok_strategy = make_runtime(allow_symbols=["SIM:AAA"])
    assert ok_strategy.ingest(raw, sign(SECRET, raw), now_ns=NOW).accepted
