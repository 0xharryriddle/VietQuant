"""Kill switch: the sans-IO triggers and state files, the runtime's automatic trips, and the
node's actions (cancel_all at every broker within one loop turn, flatten, state file, trigger
file, restart refusal), the audited re-arm, per-node files and the upgrade from shared ones,
the refusal to flatten without a broker-side reduce-only check, and the daily-loss window
across a restart.  Fake brokers, no network."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import signal
import time
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import pytest
from test_runtime_reconcile import (
    BN,
    HL,
    NS,
    RULES,
    T0,
    FakeBroker,
    FakeFeed,
    StubVenue,
    drive,
    factory,
    make_runtime,
    node_config,
    quote,
    reconnect_marker,
    until,
    venue_order,
    venue_position,
)

from vietquant.adapters.base import AdapterError, UnknownOutcome
from vietquant.core.domain import Side
from vietquant.runtime.events import (
    AccountEvent,
    FillEvent,
    LogEvent,
    OrderState,
    QuoteTick,
    TradeTick,
)
from vietquant.runtime.kernel import Runtime
from vietquant.runtime.killswitch import (
    Code,
    KillConfig,
    KillMonitor,
    KillState,
    KillStateError,
    audit_path,
    read_request,
    read_state,
    request_kill,
    reset,
    write_state,
)
from vietquant.runtime.node import UNATTENDED_REFUSAL, TradingNode
from vietquant.runtime.nodeconfig import NodeConfigError, killswitch_paths
from vietquant.runtime.strategy import Strategy, register_strategy

D = Decimal
S = OrderState
MS = 1_000_000


def tick(ts: int) -> QuoteTick:
    return QuoteTick(
        ts_event=ts,
        ts_init=ts,
        instrument=HL,
        bid=D(99),
        bid_size=D(1),
        ask=D(101),
        ask_size=D(1),
    )


class Idle(Strategy):
    name = "idle"


@pytest.fixture(autouse=True, scope="module")
def _register_idle():
    from vietquant.runtime import strategy as module

    register_strategy("idle", Idle)
    yield
    module.STRATEGIES.pop("idle", None)


# -- the sans-IO core -------------------------------------------------------------------------


def test_config_is_strict():
    assert KillConfig.from_dict(None) == KillConfig() and not KillConfig().monitors
    cfg = KillConfig.from_dict({"stale_data_ms": 500, "reject_rate": 0.5, "flatten": True})
    assert cfg.monitors and cfg.flatten
    for bad, message in (
        ({"stale_ms": 5}, "unknown keys"),
        ({"stale_data_ms": 0}, "stale_data_ms"),
        ({"reject_rate": 1.5}, "fraction"),
        ({"reject_rate": "half"}, "reject_rate"),
        ({"disconnect_s": -1}, "disconnect_s"),
        ({"flatten": "yes"}, "flatten"),
        ({"state_file": ""}, "state_file"),
        ({"poll_s": True}, "poll_s"),
    ):
        with pytest.raises(ValueError, match=message):
            KillConfig.from_dict(bad)


def test_monitor_trips_on_stale_market_data_per_instrument():
    m = KillMonitor(KillConfig(stale_data_ms=100))
    m.start(0, [HL, BN])
    m.on_market(HL, 50 * MS)
    m.on_market("OTHER:X", 50 * MS)  # not watched: ignored
    assert m.check(99 * MS) is None
    trigger = m.check(101 * MS)  # BN never delivered anything
    assert trigger is not None and trigger.code == Code.STALE_DATA
    assert trigger.details["instrument"] == BN and "101 ms" in trigger.reason
    assert "no market data" in trigger.reason
    m.on_market(BN, 120 * MS)
    assert m.check(140 * MS) is None  # HL is 90 ms old, BN 20 ms
    assert m.check(160 * MS).details["instrument"] == HL  # type: ignore[union-attr]


def test_monitor_ages_market_data_by_its_exchange_time_not_by_its_arrival():
    m = KillMonitor(KillConfig(stale_data_ms=100))
    m.start(0, [HL])
    m.on_market(HL, 400 * MS)  # stamped at 400 ms ...
    assert m.check(500 * MS) is None  # ... exactly the limit is still fresh
    m.on_market(HL, 450 * MS)  # one more event keeps arriving, but it is stamped 101 ms back
    trigger = m.check(551 * MS)
    assert trigger is not None and trigger.code == Code.STALE_DATA
    assert trigger.details == {"instrument": HL, "age_ms": "101"}
    assert "latest market data" in trigger.reason and "101 ms old" in trigger.reason
    m.on_market(HL, 560 * MS)  # the feed caught up: the latest event decides
    assert m.check(561 * MS) is None
    m.on_market(HL, 300 * MS)  # a late event older than the newest one ...
    assert m.check(565 * MS) is None  # ... leaves the data 5 ms old, not 265 ms
    assert m.check(661 * MS) is not None  # the newest stamp, 560 ms, is now 101 ms old
    m.rearm(670 * MS)  # a reset forgets the age of the event that tripped it
    assert m.check(671 * MS) is None


def test_a_lagging_feed_trips_the_switch_through_the_runtime_even_when_its_events_just_arrived():
    rt = Runtime(
        rules={"*": RULES},
        venue=StubVenue(),
        initial_cash=D(10_000),
        killswitch=KillConfig(stale_data_ms=100),
    )
    rt.add_strategy(Strategy("watcher", [HL]))
    rt.start(T0)
    rt.process([tick(T0 + 10 * MS)])
    rt.clock.advance_to(T0 + 20 * MS)
    rt.check_kill_triggers()
    assert not rt.risk.killed

    def late(now: int) -> QuoteTick:  # stamped 250 ms before it reached the node
        return QuoteTick(
            ts_event=now - 250 * MS,
            ts_init=now,
            instrument=HL,
            bid=D(99),
            bid_size=D(1),
            ask=D(101),
            ask_size=D(1),
        )

    rt.process([late(T0 + 30 * MS)])  # older than the event of T0 + 10 ms
    rt.check_kill_triggers()  # the newest data is still 20 ms old
    assert not rt.risk.killed
    rt.process([late(T0 + 300 * MS)])  # the newest event now is 250 ms old
    rt.check_kill_triggers()  # 0 ms of silence, but the data is 250 ms old
    assert rt.risk.killed and rt.kill_code == Code.STALE_DATA
    assert "250 ms old" in rt.risk.kill_reason


def test_an_event_stamped_in_the_future_does_not_keep_a_silent_feed_fresh():
    rt = Runtime(
        rules={"*": RULES},
        venue=StubVenue(),
        initial_cash=D(10_000),
        killswitch=KillConfig(stale_data_ms=100),
    )
    rt.add_strategy(Strategy("watcher", [HL]))
    rt.start(T0)
    ahead = QuoteTick(  # the exchange clock runs an hour ahead of the node's
        ts_event=T0 + 3_600_000 * MS,
        ts_init=T0 + 10 * MS,
        instrument=HL,
        bid=D(99),
        bid_size=D(1),
        ask=D(101),
        ask_size=D(1),
    )
    rt.process([ahead])
    rt.clock.advance_to(T0 + 60 * MS)
    rt.check_kill_triggers()  # 50 ms after it arrived
    assert not rt.risk.killed
    rt.clock.advance_to(T0 + 150 * MS)  # nothing more arrives
    rt.check_kill_triggers()
    assert rt.risk.killed and rt.kill_code == Code.STALE_DATA
    assert "140 ms old" in rt.risk.kill_reason


def test_monitor_trips_on_the_share_of_orders_the_venue_rejected_in_a_window():
    cfg = KillConfig(reject_rate=0.5, reject_window_s=10, reject_min_orders=4)
    m = KillMonitor(cfg)
    for _ in range(4):
        m.on_order(0)
    assert m.on_reject(0) is None  # 1 of 4
    for _ in range(4):
        m.on_order(20 * NS)  # the first window is over
    assert m.on_reject(20 * NS) is None  # 1 of 4 again: the old reject has aged out
    trigger = m.on_reject(20 * NS)
    assert trigger is not None and trigger.code == Code.REJECT_RATE
    assert trigger.details == {"sent": "4", "rejected": "2"}
    # too few orders in the window: even all rejected is no trip
    few = KillMonitor(cfg)
    few.on_order(0)
    assert few.on_reject(0) is None and few.check(0) is None


def test_monitor_trips_on_a_silent_feed_and_on_a_long_reconnect_gap():
    m = KillMonitor(KillConfig(disconnect_s=2))
    m.watch_feed("hl", 0)
    assert m.check(NS) is None
    silent = m.check(3 * NS)
    assert (
        silent is not None and silent.code == Code.DISCONNECTED and silent.details["feed"] == "hl"
    )
    m.on_feed("hl", NS)
    away = m.on_reconnect("hl", 5 * NS)  # nothing between 1 s and 5 s
    assert away is not None and away.code == Code.DISCONNECTED
    assert m.on_reconnect("hl", 5 * NS + NS // 2) is None  # a half-second blip
    m.rearm(10 * NS)
    assert m.check(11 * NS) is None  # the silence is measured from the re-arm


def test_state_and_request_files_round_trip(tmp_path):
    state_file = tmp_path / "state" / "kill.json"
    assert read_state(state_file) is None
    state = KillState(True, Code.STALE_DATA, "no data", T0, {"instrument": HL})
    write_state(state_file, state)
    assert read_state(state_file) == state
    assert [p.name for p in state_file.parent.iterdir()] == ["kill.json"]  # no temp file left
    state_file.write_text("{nope")
    with pytest.raises(KillStateError, match="not valid JSON"):
        read_state(state_file)
    state_file.write_text(json.dumps({"armed": False}))
    with pytest.raises(KillStateError, match="not a vietquant.killswitch"):
        read_state(state_file)

    trigger = tmp_path / "KILL"
    assert read_request(trigger) is None
    assert request_kill(trigger, "operator says stop", T0) is True
    assert request_kill(trigger, "again", T0) is False  # the first request stands
    assert read_request(trigger) == "operator says stop"
    trigger.write_text("plain text reason\n")
    assert read_request(trigger) == "plain text reason"


def test_reset_clears_the_trigger_and_keeps_the_audit_trail(tmp_path):
    state_file, trigger = tmp_path / "kill.json", tmp_path / "KILL"
    assert reset(state_file, trigger, T0, by="cli:ops") is None  # nothing was armed
    assert not audit_path(state_file, trigger).exists()  # and nothing to audit
    write_state(state_file, KillState(True, Code.RECONCILE, "drift", T0))
    request_kill(trigger, "stop", T0)
    previous = reset(state_file, trigger, T0 + NS, by="cli:ops", reason="account checked")
    assert previous is not None and previous.reason == "drift" and not trigger.exists()
    after = read_state(state_file)
    assert after is not None and not after.armed
    assert after.code == Code.RECONCILE and after.details["reset_ts_ns"] == str(T0 + NS)
    assert after.details["reset_by"] == "cli:ops"
    (line,) = audit_path(state_file, trigger).read_text().splitlines()
    entry = json.loads(line)
    assert entry["action"] == "rearm" and entry["by"] == "cli:ops"
    assert entry["reason"] == "account checked" and entry["ts_ns"] == T0 + NS
    assert (entry["code"], entry["kill_reason"]) == (Code.RECONCILE, "drift")
    assert reset(state_file, trigger, T0 + 2 * NS, by="cli:ops") is None  # already clear
    with pytest.raises(ValueError, match="who decided"):
        reset(state_file, trigger, T0, by=" ")


def test_a_reset_writes_its_audit_line_first_and_clears_nothing_without_it(tmp_path):
    state_file, trigger = tmp_path / "kill.json", tmp_path / "KILL"
    write_state(state_file, KillState(True, Code.DAILY_LOSS, "loss", T0))
    request_kill(trigger, "stop", T0)
    blocked = audit_path(state_file, trigger)
    blocked.mkdir()  # the audit line cannot be appended: a directory sits where the file goes
    with pytest.raises(OSError):
        reset(state_file, trigger, T0 + NS, by="cli:ops")
    state = read_state(state_file)
    assert state is not None and state.armed and trigger.exists()  # nothing was cleared

    node = build_node(tmp_path, node_config(), FakeFeed([quote()]), **{"fake-broker": FakeBroker()})
    node.kill("operator")
    blocked_node = audit_path(tmp_path / "vietquant-killswitch.json", None)
    blocked_node.unlink()  # the kill's own audit line went in; now block the re-arm's
    blocked_node.mkdir()
    with pytest.raises(OSError):
        node.reset_kill_switch(by="api:carol")
    assert node.runtime.risk.killed  # a re-arm without its audit line does not happen
    assert read_state(tmp_path / "vietquant-killswitch.json").armed


# -- automatic trips inside the runtime -------------------------------------------------------


def test_each_trigger_family_leaves_its_code():
    rt = make_runtime(risk={"max_consecutive_rejects": 2})
    for _ in range(2):
        rt.submit_order("s", HL, Side.BUY, D("0.0001"))  # below the lot size
    assert rt.risk.killed and rt.kill_code == Code.CONSECUTIVE_REJECTS

    rt = make_runtime(risk={"daily_loss_limit": "50"})
    cid = rt.submit_order("s", HL, Side.BUY, D(1))
    rt._on_venue_event(
        FillEvent(
            ts_event=T0,
            ts_init=T0,
            client_order_id=cid,
            instrument=HL,
            side=Side.BUY,
            price=D(100),
            quantity=D(1),
        )
    )
    assert not rt.risk.killed
    rt.process(
        [TradeTick(ts_event=T0 + NS, ts_init=T0 + NS, instrument=HL, price=D(40), size=D(1))]
    )
    assert rt.risk.killed and rt.kill_code == Code.DAILY_LOSS

    rt = make_runtime()
    rt.kill_switch("by hand")
    assert rt.kill_code == Code.MANUAL


def test_a_venue_position_beyond_the_limit_trips_the_switch_at_once():
    rt = make_runtime(risk={"max_position_by_instrument": {HL: "1"}})
    rt._on_venue_event(venue_position(HL, "1"))
    assert not rt.risk.killed
    rt._on_venue_event(venue_position(HL, "1.5"))
    assert rt.risk.killed and rt.kill_code == Code.POSITION_LIMIT
    assert "1.5 of HYPERLIQUID:BTC exceeds the limit 1" in rt.risk.kill_reason


def test_reject_rate_counts_what_the_venue_refused_not_the_risk_engine():
    rt = Runtime(
        rules={"*": RULES},
        venue=StubVenue(),
        initial_cash=D(10_000),
        killswitch=KillConfig(reject_rate=0.5, reject_min_orders=4),
    )
    rt.start(T0)
    for _ in range(6):  # refused by the risk engine: never reached the venue
        rt.submit_order("s", HL, Side.BUY, D("0.0001"))
    assert not rt.risk.killed
    cids = [rt.submit_order("s", HL, Side.BUY, D("0.1"), "limit", D(100 + i)) for i in range(4)]
    for cid in cids[:2]:
        rt._on_venue_event(venue_order(HL, cid, "", state=S.REJECTED, ts=T0))
    assert rt.risk.killed and rt.kill_code == Code.REJECT_RATE
    assert rt.venue.canceled == cids[2:]  # the two still-open orders were cancelled


def test_a_refusal_that_is_the_orders_own_answer_does_not_count_toward_the_reject_rate():
    from vietquant.runtime.events import WOULD_TAKE, OrderEvent

    rt = Runtime(
        rules={"*": RULES},
        venue=StubVenue(),
        initial_cash=D(10_000),
        killswitch=KillConfig(reject_rate=0.5, reject_min_orders=4),
    )
    rt.start(T0)
    published: list[OrderEvent] = []
    rt.bus.subscribe(OrderEvent, published.append)
    cids = [rt.submit_order("s", HL, Side.BUY, D("0.1"), "limit", D(100 + i)) for i in range(4)]
    for cid in cids[:3]:  # post-only quotes the venue refused because they would have crossed
        refused = venue_order(HL, cid, "", state=S.REJECTED, ts=T0)
        rt._on_venue_event(dataclasses.replace(refused, reason_code=WOULD_TAKE))
    assert not rt.risk.killed
    rejected = [e for e in published if e.state is S.REJECTED]
    assert [(e.client_order_id, e.reason_code) for e in rejected] == [
        (cid, WOULD_TAKE) for cid in cids[:3]
    ]  # the strategy still hears of each refusal, with its code
    more = [rt.submit_order("s", HL, Side.BUY, D("0.1"), "limit", D(90 + i)) for i in range(2)]
    rt._on_venue_event(venue_order(HL, cids[3], "", state=S.REJECTED, ts=T0))
    rt._on_venue_event(venue_order(HL, more[0], "", state=S.REJECTED, ts=T0))
    assert not rt.risk.killed  # 2 failures of the 6 orders sent
    rt._on_venue_event(venue_order(HL, more[1], "", state=S.REJECTED, ts=T0))
    assert rt.risk.killed and "venue rejected 3 of 6 orders" in rt.risk.kill_reason


def test_an_order_the_node_held_back_leaves_the_reject_rate_window():
    monitor = KillMonitor(KillConfig(reject_rate=0.5, reject_window_s=10, reject_min_orders=2))
    monitor.start(0)
    for ts in (1, 2, 3, 4):
        monitor.on_order(ts)
    monitor.on_withheld(3)  # refused by the node before the broker call
    monitor.on_withheld(4)
    trigger = monitor.on_reject(5)  # 1 refusal of the 2 orders that reached the venue
    assert trigger is not None and trigger.code == Code.REJECT_RATE
    assert "venue rejected 1 of 2 orders" in trigger.reason


def test_exits_held_back_by_an_unresolved_send_are_not_venue_rejections(tmp_path):
    from vietquant.backtest.orders import OrderSpec

    class LosesFirstReply(FakeBroker):
        async def submit(self, order):
            if not self.submitted:
                self.submitted.append(order)
                raise UnknownOutcome("HTTP 503")
            await super().submit(order)

    broker = LosesFirstReply(positions={HL: ("5", "100")})  # does not enforce reduce-only
    config = node_config(
        killswitch={
            "poll_s": 0.02,
            "reject_rate": 0.5,
            "reject_min_orders": 5,
            "cancel_timeout_s": 0.5,
        },
        reconcile={"enabled": False},
    )
    node = build_node(tmp_path, config, FakeFeed([quote(), 30.0]), **{"fake-broker": broker})

    async def scenario():
        rt = node.runtime
        rt.submit_order("s", HL, Side.BUY, D(1), "limit", D(90), "gtc")  # its reply is lost
        await until(lambda: len(broker.submitted) == 1)
        exits = [
            rt.submit_order(
                "s", HL, Side.SELL, D(1), "market", None, "ioc", spec=OrderSpec(reduce_only=True)
            )
            for _ in range(5)
        ]
        await until(lambda: all(rt.oms.get(cid).state is S.REJECTED for cid in exits))
        assert all("is unresolved" in rt.oms.get(cid).reason for cid in exits)
        assert len(broker.submitted) == 1  # none of the exits reached the broker
        assert not rt.risk.killed

    asyncio.run(drive(node, scenario))


def test_stale_data_and_silent_feed_trip_through_check_kill_triggers():
    rt = Runtime(
        rules={"*": RULES},
        venue=StubVenue(),
        initial_cash=D(10_000),
        killswitch=KillConfig(stale_data_ms=100, disconnect_s=1),
    )
    rt.add_strategy(Strategy("watcher", [HL]))
    rt.start(T0)
    rt.watch_feed("hl-ws")
    rt.process([tick(T0 + 10 * MS)])
    rt.observe_feed("hl-ws", tick(T0 + 10 * MS))
    rt.clock.advance_to(T0 + 50 * MS)
    rt.check_kill_triggers()
    assert not rt.risk.killed
    rt.process([tick(T0 + 60 * MS)])
    rt.observe_feed("hl-ws", tick(T0 + 60 * MS))
    rt.clock.advance_to(T0 + 150 * MS)  # 90 ms since the last data: inside the 100 ms limit
    rt.check_kill_triggers()
    assert not rt.risk.killed
    rt.clock.advance_to(T0 + 170 * MS)
    rt.check_kill_triggers()
    assert rt.risk.killed and rt.kill_code == Code.STALE_DATA

    rt.rearm()
    rt.check_kill_triggers()  # silence is measured from the re-arm, so nothing trips at once
    assert not rt.risk.killed
    rt.clock.advance_to(T0 + 170 * MS + 2 * NS)  # the feed stayed silent for 2 s
    rt.check_kill_triggers()
    assert rt.risk.killed and rt.kill_code == Code.DISCONNECTED


def test_a_reconnect_after_a_long_gap_trips_and_a_short_one_does_not():
    rt = Runtime(
        rules={"*": RULES},
        venue=StubVenue(),
        initial_cash=D(10_000),
        killswitch=KillConfig(disconnect_s=1),
    )
    rt.start(T0)
    rt.watch_feed("hl-ws")
    rt.clock.advance_to(T0 + NS // 2)
    assert rt.observe_feed("hl-ws", reconnect_marker()) is True and not rt.risk.killed
    rt.clock.advance_to(T0 + 5 * NS)
    assert rt.observe_feed("hl-ws", reconnect_marker()) is True
    assert rt.risk.killed and rt.kill_code == Code.DISCONNECTED
    assert rt.observe_feed("hl-ws", quote(HL)) is False


def test_the_kill_hook_runs_once_and_its_failure_still_cancels_the_open_orders():
    rt = make_runtime()
    cid = rt.submit_order("s", HL, Side.BUY, D("0.1"), "limit", D(100), "gtc")
    calls: list[tuple[str, str]] = []

    def boom(reason: str, code: str) -> None:
        calls.append((reason, code))
        raise RuntimeError("hook failed")

    rt.on_kill = boom
    rt.kill_switch("first", Code.MANUAL)
    rt.kill_switch("second", Code.RECONCILE)
    assert calls == [("first", Code.MANUAL)]
    assert rt.venue.canceled == [cid]  # the fallback cancel ran


def test_flatten_sends_reduce_only_ioc_orders_even_while_killed():
    rt = make_runtime()
    for instrument, side in ((HL, Side.BUY), (BN, Side.SELL)):
        cid = rt.submit_order("s", instrument, side, D(2))
        rt._on_venue_event(
            FillEvent(
                ts_event=T0,
                ts_init=T0,
                client_order_id=cid,
                instrument=instrument,
                side=side,
                price=D(100),
                quantity=D(2),
            )
        )
    rt.kill_switch("stop")
    ids = rt.flatten()
    sent = {r.instrument: r for r in rt.venue.submitted[2:]}
    assert set(ids) == {r.client_order_id for r in sent.values()}
    assert (sent[HL].side, sent[HL].quantity) == (Side.SELL, D(2))
    assert (sent[BN].side, sent[BN].quantity) == (Side.BUY, D(2))
    for request in sent.values():
        assert request.time_in_force == "ioc" and request.order_type == "market"
        assert request.tags["reduce_only"] == "1"
    assert rt.flatten({HL: D(0)}) == []  # nothing to flatten


def test_margin_figures_of_the_venue_account_reach_the_risk_engine():
    rt = make_runtime(risk={"max_margin_ratio": "0.8"})
    assert rt.risk.margin_ratio() is None  # no margin in use yet
    rt._on_venue_event(
        AccountEvent(
            ts_event=T0,
            ts_init=T0,
            currency="USD",
            cash=D(1000),
            equity=D(1000),
            buying_power=D(100),
            margin_used=D(900),
        )
    )
    assert rt.risk.margin_ratio() == D("0.9")
    cid = rt.submit_order("s", HL, Side.BUY, D("0.1"))
    assert rt.oms.get(cid).state is S.REJECTED and "max_margin_ratio" in rt.oms.get(cid).reason
    from vietquant.backtest.orders import OrderSpec

    reduce = rt.submit_order("s", HL, Side.SELL, D("0.1"), spec=OrderSpec(reduce_only=True))
    assert rt.oms.get(reduce).state is S.SUBMITTED  # reducing orders always pass


# -- the node ------------------------------------------------------------------------------------


class WithoutCancelAll(FakeBroker):
    cancel_all = None  # a broker that predates the cancel_all contract


def two_brokers(**options):
    hl = options.get("hl") or FakeBroker("hl-broker", positions=options.get("hl_positions"))
    bn = options.get("bn") or FakeBroker("bn-broker")
    config = node_config(
        venue={
            "type": "broker",
            "brokers": [
                {"provider": "hl-broker", "venues": ["HYPERLIQUID"]},
                {"provider": "bn-broker", "venues": ["BINANCE_USDM"]},
            ],
        },
        **options.get("config", {}),
    )
    return hl, bn, config


def build_node(tmp_path, config, feed, **brokers):
    return TradingNode(
        config,
        base_dir=tmp_path,
        rules={"*": RULES},
        provider_factory=factory(feed, **brokers),
    )


def rest_one_order_each(node):
    rt = node.runtime
    cids = [
        rt.submit_order("s", HL, Side.BUY, D("0.1"), "limit", D(90), "gtc"),
        rt.submit_order("s", BN, Side.BUY, D("0.1"), "limit", D(90), "gtc"),
    ]
    return cids


def test_kill_runs_cancel_all_on_every_broker_within_one_event_loop_turn(tmp_path):
    hl, bn, config = two_brokers()
    node = build_node(
        tmp_path, config, FakeFeed([quote(), 30.0]), **{"hl-broker": hl, "bn-broker": bn}
    )

    async def scenario():
        cids = rest_one_order_each(node)
        await until(lambda: hl.resting and bn.resting)
        await until(lambda: all(node.runtime.oms.get(c).state is S.ACCEPTED for c in cids))
        node.kill("operator")
        assert node.runtime.risk.killed
        assert hl.calls.count("cancel_all") == 0  # nothing has run yet ...
        await asyncio.sleep(0)  # ... one turn of the event loop later
        assert hl.calls.count("cancel_all") == 1 and bn.calls.count("cancel_all") == 1
        await until(lambda: all(node.runtime.oms.get(c).state is S.CANCELED for c in cids))
        assert not any(c.startswith("cancel:") for c in hl.calls + bn.calls)  # no per-order sweep
        blocked = node.runtime.submit_order("s", HL, Side.BUY, D("0.1"), "limit", D(90), "gtc")
        assert node.runtime.oms.get(blocked).state is S.REJECTED
        assert not any(r.client_order_id == blocked for r in hl.submitted)

    result = asyncio.run(drive(node, scenario))
    assert result.killed and result.kill_code == Code.MANUAL and result.kill_reason == "operator"
    state = read_state(tmp_path / "vietquant-killswitch.json")
    assert state is not None and state.armed and state.reason == "operator"
    assert state.details == {"mode": "testnet"}
    assert sum("KILL SWITCH" in log.message for log in result.logs) == 1


def test_a_broker_without_cancel_all_gets_per_order_cancels(tmp_path):
    hl, bn, config = two_brokers(hl=WithoutCancelAll("hl-broker"))
    node = build_node(
        tmp_path, config, FakeFeed([quote(), 30.0]), **{"hl-broker": hl, "bn-broker": bn}
    )

    async def scenario():
        hl_cid, bn_cid = rest_one_order_each(node)
        await until(lambda: hl.resting and bn.resting)
        await until(lambda: node.runtime.oms.get(bn_cid).state is S.ACCEPTED)
        await until(lambda: node.runtime.oms.get(hl_cid).state is S.ACCEPTED)
        node.kill("operator")
        await asyncio.sleep(0)
        assert bn.calls.count("cancel_all") == 1 and "cancel_all" not in hl.calls
        await until(lambda: not node.runtime.oms.open_orders())
        assert f"cancel:{hl_cid}" in hl.calls and not any(c.startswith("cancel:") for c in bn.calls)

    asyncio.run(drive(node, scenario))


def test_a_cancel_that_failed_during_the_kill_is_sent_again(tmp_path):
    class FailsOnce(WithoutCancelAll):
        failures = 1

        async def cancel(self, client_order_id: str) -> None:
            if self.failures:
                self.failures -= 1
                self.calls.append(f"cancel:{client_order_id}")
                raise AdapterError("HTTP 502")
            await super().cancel(client_order_id)

    broker = FailsOnce()
    config = node_config(killswitch={"poll_s": 0.02, "cancel_timeout_s": 0.5})
    node = build_node(tmp_path, config, FakeFeed([quote(), 30.0]), **{"fake-broker": broker})

    async def scenario():
        rt = node.runtime
        cid = rt.submit_order("s", HL, Side.BUY, D("0.1"), "limit", D(90), "gtc")
        await until(lambda: rt.oms.get(cid).state is S.ACCEPTED)
        node.kill("operator")
        await until(lambda: broker.calls.count(f"cancel:{cid}") == 1)
        await asyncio.sleep(0.1)  # within cancel_timeout_s of the kill: no second cancel yet
        assert broker.calls.count(f"cancel:{cid}") == 1 and cid in broker.resting
        await until(lambda: rt.oms.get(cid).state is S.CANCELED)
        assert broker.calls.count(f"cancel:{cid}") == 2 and broker.resting == {}

    result = asyncio.run(drive(node, scenario))
    assert any(
        "1 order(s) still open at the venue; cancelling again" in e.message for e in result.logs
    )


class CancelsFail(WithoutCancelAll):
    """No ``cancel_all`` and no dead man's switch; every cancel fails until ``refuse_until``
    (a ``time.monotonic()`` value, forever by default)."""

    refuse_until = float("inf")

    async def cancel(self, client_order_id: str) -> None:
        if time.monotonic() < self.refuse_until:
            self.calls.append(f"cancel:{client_order_id}")
            raise AdapterError("HTTP 503")
        await super().cancel(client_order_id)


def test_the_resend_of_a_killed_node_s_cancels_slows_down(tmp_path):
    broker = CancelsFail()  # the venue ended the order, but its report was lost
    config = node_config(killswitch={"poll_s": 0.02, "cancel_timeout_s": 0.1})
    node = build_node(tmp_path, config, FakeFeed([quote(), 30.0]), **{"fake-broker": broker})
    broker.refuse_until = 0.0

    async def scenario():
        rt = node.runtime
        cid = rt.submit_order("s", HL, Side.BUY, D("0.1"), "limit", D(90), "gtc")
        await until(lambda: rt.oms.get(cid).state is S.ACCEPTED)
        broker.refuse_until = float("inf")
        node.kill("operator")
        await asyncio.sleep(1.0)  # resends 0.1, 0.3 and 0.7 s after the kill; the next at 1.5 s
        assert broker.calls.count(f"cancel:{cid}") == 4
        broker.refuse_until = 0.0  # the stop's own cancels get through

    result = asyncio.run(drive(node, scenario))
    passes = [e.message for e in result.logs if "cancelling again (pass" in e.message]
    assert len(passes) == 2 and "(pass 2, the next in 0.4 s)" in passes[1]  # pass 3: not logged
    failed = [e.message for e in result.logs if e.message.startswith("broker cancel failed")]
    assert len(failed) == 3 and failed[2].endswith("(failure 4 for this order)")  # 1, 2, 4


def test_a_kill_that_ends_the_node_keeps_cancelling_until_the_order_is_gone(tmp_path):
    broker = CancelsFail()
    broker.refuse_until = 0.0

    def feed_dies() -> None:
        broker.refuse_until = time.monotonic() + 0.6  # the broker answers 503 for 0.6 s
        raise RuntimeError("feed gone")

    config = node_config(killswitch={"poll_s": 0.02, "cancel_timeout_s": 2})
    node = build_node(
        tmp_path, config, FakeFeed([quote(), 0.3, feed_dies]), **{"fake-broker": broker}
    )

    async def main():
        task = asyncio.create_task(node.run_live(install_signal_handlers=False))
        await until(lambda: node.runtime._started)
        cid = node.runtime.submit_order("s", HL, Side.BUY, D("0.1"), "limit", D(90), "gtc")
        await until(lambda: node.runtime.oms.get(cid).state is S.ACCEPTED)
        return cid, await asyncio.wait_for(task, 5)

    cid, result = asyncio.run(main())
    assert result.killed and node.runtime.kill_code == Code.FEED_FAILED
    assert broker.resting == {} and broker.calls.count(f"cancel:{cid}") >= 3
    assert not any("switch left armed" in e.message for e in result.logs)  # this broker has none


def test_a_stop_names_the_orders_left_at_a_broker_without_a_dead_man_switch(tmp_path):
    broker = CancelsFail()
    broker.refuse_until = 0.0
    config = node_config(killswitch={"poll_s": 0.02, "cancel_timeout_s": 0.3})
    node = build_node(tmp_path, config, FakeFeed([quote(), 30.0]), **{"fake-broker": broker})
    sent: list[str] = []

    async def scenario():
        rt = node.runtime
        sent.append(rt.submit_order("s", HL, Side.BUY, D("0.1"), "limit", D(90), "gtc"))
        await until(lambda: rt.oms.get(sent[0]).state is S.ACCEPTED)
        broker.refuse_until = float("inf")
        node.kill("operator")

    result = asyncio.run(drive(node, scenario))
    venue_id = node.runtime.oms.get(sent[0]).venue_order_id
    errors = [e for e in result.logs if e.level == "error" and "may still be working" in e.message]
    assert len(errors) == 1
    assert f"{sent[0]} (venue id {venue_id}) {HL} buy 0.1" in errors[0].message
    assert not any("switch left armed" in e.message for e in result.logs)


def test_an_order_entry_outage_trips_the_switch_after_max_consecutive_rejects_holds(tmp_path):
    class EntryDown(FakeBroker):
        down = False

        async def submit(self, order):
            if self.down:
                self.submitted.append(order)
                raise UnknownOutcome("POST /order: HTTP 503")
            await super().submit(order)

    broker = EntryDown()
    config = node_config(
        risk={"max_consecutive_rejects": 5},
        killswitch={"poll_s": 0.02, "cancel_timeout_s": 0.3},
        reconcile={"enabled": False},
    )
    node = build_node(tmp_path, config, FakeFeed([quote(), 30.0]), **{"fake-broker": broker})
    node._slots[0].venue._delays = (30.0,)  # the lost send stays unresolved during the test

    async def scenario():
        rt = node.runtime

        def buy(instrument: str) -> str:
            return rt.submit_order("s", instrument, Side.BUY, D("0.1"), "limit", D(90), "gtc")

        async def held_back(instrument: str, count: int) -> None:
            cids = [buy(instrument) for _ in range(count)]
            await until(lambda: all(rt.oms.get(c).state is S.REJECTED for c in cids))

        broker.down = True
        lost = buy(HL)  # its outcome is unknown: later orders on HL wait for it
        await until(lambda: len(broker.submitted) == 1)
        await held_back(HL, 3)
        broker.down = False
        taken = buy(BN)  # the broker takes an order: the streak starts again
        await until(lambda: rt.oms.get(taken).state is S.ACCEPTED)
        await held_back(HL, 4)
        assert not rt.risk.killed
        await held_back(HL, 1)  # 5 in a row
        assert rt.risk.killed and rt.kill_code == Code.CONSECUTIVE_REJECTS
        assert rt.risk.kill_reason.startswith("5 orders in a row held back before the broker")
        assert f"the send of {lost} on {HL} is unresolved" in rt.risk.kill_reason

    result = asyncio.run(drive(node, scenario))
    counts = [
        e.data["held_back"]
        for e in result.logs
        if e.level == "warning" and "held back before the broker" in e.message
    ]
    assert counts == ["1", "2", "1", "2", "4"]  # each streak: the 1st, 2nd and 4th hold


def test_a_re_arm_that_cannot_write_the_kill_keeps_its_request_file(tmp_path, monkeypatch):
    disk = FlakyDisk()  # the state folder cannot be written; the request file lives elsewhere
    monkeypatch.setattr("vietquant.runtime.nodekill.write_state", disk)
    monkeypatch.setattr("vietquant.runtime.killswitch.write_state", disk)
    request = tmp_path / "vietquant-kill"
    node = build_node(
        tmp_path, node_config(), FakeFeed([quote(), 30.0]), **{"fake-broker": FakeBroker()}
    )

    async def scenario():
        disk.full = True
        request_kill(request, "operator", T0)
        await until(lambda: node.runtime.risk.killed)
        with pytest.raises(OSError):
            node.reset_kill_switch(by="chat:alice")
        assert node.runtime.risk.killed and request.exists()
        crashed_and_restarted = build_node(
            tmp_path, node_config(), FakeFeed([quote()]), **{"fake-broker": FakeBroker()}
        )
        with pytest.raises(NodeConfigError, match="kill request file"):
            await crashed_and_restarted.run_live(install_signal_handlers=False)
        disk.full = False  # the stop of the first node can write its kill

    asyncio.run(drive(node, scenario))


def test_a_failing_cancel_all_falls_back_to_cancelling_the_orders_one_by_one(tmp_path):
    hl, bn, config = two_brokers()
    hl.fail_cancel_all = True
    node = build_node(
        tmp_path, config, FakeFeed([quote(), 30.0]), **{"hl-broker": hl, "bn-broker": bn}
    )

    async def scenario():
        hl_cid, bn_cid = rest_one_order_each(node)
        await until(lambda: node.runtime.oms.get(hl_cid).state is S.ACCEPTED)
        await until(lambda: node.runtime.oms.get(bn_cid).state is S.ACCEPTED)
        node.kill("operator")
        await until(lambda: not node.runtime.oms.open_orders())
        assert hl.calls.index("cancel_all") < hl.calls.index(f"cancel:{hl_cid}")
        assert not any(c.startswith("cancel:") for c in bn.calls)  # the healthy one needed none

    result = asyncio.run(drive(node, scenario))
    assert any(
        "cancel_all at hl-broker failed: AdapterError: HTTP 503" in e.message for e in result.logs
    )


def enforcing(*brokers: FakeBroker) -> None:
    """Make fake brokers declare that the venue enforces reduce-only orders."""
    for broker in brokers:
        broker.info = dataclasses.replace(broker.info, reduce_only=True)


def test_flatten_follows_the_cancels_with_reduce_only_ioc_orders(tmp_path):
    hl, bn, config = two_brokers(
        hl_positions={HL: ("2", "100")}, config={"killswitch": {"poll_s": 0.02, "flatten": True}}
    )
    enforcing(hl, bn)
    node = build_node(
        tmp_path, config, FakeFeed([quote(), 30.0]), **{"hl-broker": hl, "bn-broker": bn}
    )

    async def scenario():
        (hl_cid, _) = rest_one_order_each(node)
        await until(lambda: node.runtime.oms.get(hl_cid).state is S.ACCEPTED)
        node.kill("operator")
        await until(lambda: any(r.tags.get("reduce_only") == "1" for r in hl.submitted))
        flat = next(r for r in hl.submitted if r.tags.get("reduce_only") == "1")
        assert (flat.side, flat.quantity, flat.time_in_force, flat.order_type) == (
            Side.SELL,
            D(2),
            "ioc",
            "market",
        )
        assert hl.calls.index("cancel_all") < hl.calls.index(f"submit:{flat.client_order_id}")
        await until(lambda: node.runtime.oms.get(flat.client_order_id).state is S.FILLED)
        assert hl.book[HL][0] == 0  # the venue position is closed
        assert not any(r.tags.get("reduce_only") for r in bn.submitted)  # Binance had none

    asyncio.run(drive(node, scenario))


def test_nothing_is_flattened_unless_asked(tmp_path):
    hl, bn, config = two_brokers(hl_positions={HL: ("2", "100")})
    node = build_node(
        tmp_path, config, FakeFeed([quote(), 30.0]), **{"hl-broker": hl, "bn-broker": bn}
    )

    async def scenario():
        node.kill("operator")
        await until(lambda: "cancel_all" in hl.calls)
        await asyncio.sleep(0.1)
        assert not hl.submitted

    asyncio.run(drive(node, scenario))


def test_the_trigger_file_trips_a_running_node(tmp_path):
    broker = FakeBroker()
    node = build_node(tmp_path, node_config(), FakeFeed([quote(), 30.0]), **{"fake-broker": broker})

    async def scenario():
        await asyncio.sleep(0.05)
        assert not node.runtime.risk.killed
        request_kill(tmp_path / "vietquant-kill", "stop now please", T0)
        await until(lambda: node.runtime.risk.killed)
        assert node.runtime.kill_code == Code.FILE
        assert "stop now please" in node.runtime.risk.kill_reason
        await until(lambda: "cancel_all" in broker.calls)

    asyncio.run(drive(node, scenario))


def test_a_restart_is_refused_until_the_switch_is_reset_explicitly(tmp_path):
    broker = FakeBroker()
    node = build_node(tmp_path, node_config(), FakeFeed([quote(), 30.0]), **{"fake-broker": broker})

    async def scenario():
        node.kill("operator")

    asyncio.run(drive(node, scenario))
    second = build_node(
        tmp_path, node_config(), FakeFeed([quote(), 0.05]), **{"fake-broker": FakeBroker()}
    )
    with pytest.raises(NodeConfigError, match=r"kill switch is armed \(manual: operator.*--reset"):
        asyncio.run(second.run_live(install_signal_handlers=False))
    assert second.reset_kill_switch() is True  # the human decision
    state = read_state(tmp_path / "vietquant-killswitch.json")
    assert state is not None and not state.armed and state.reason == "operator"
    assert second.reset_kill_switch() is False
    result = asyncio.run(second.run_live(install_signal_handlers=False))
    assert not result.killed


def test_a_pending_kill_request_blocks_the_start_and_reset_removes_it(tmp_path):
    request_kill(tmp_path / "vietquant-kill", "stop", T0)
    node = build_node(tmp_path, node_config(), FakeFeed([quote()]), **{"fake-broker": FakeBroker()})
    with pytest.raises(NodeConfigError, match="kill request file"):
        asyncio.run(node.run_live(install_signal_handlers=False))
    node.reset_kill_switch()
    assert not (tmp_path / "vietquant-kill").exists()
    asyncio.run(node.run_live(install_signal_handlers=False))


def test_a_re_arm_that_cannot_remove_a_request_file_leaves_the_switch_armed(tmp_path, monkeypatch):
    request = tmp_path / "config" / "vietquant-kill-x"  # in a folder the node cannot write

    def node() -> TradingNode:
        return TradingNode(
            node_config(),
            base_dir=tmp_path,
            rules={"*": RULES},
            provider_factory=factory(FakeFeed([quote(), 30.0]), **{"fake-broker": FakeBroker()}),
            request_files=(request,),
        )

    real_unlink = Path.unlink

    def unlink(path: Path, missing_ok: bool = False) -> None:
        if path == request:
            raise PermissionError(13, "Permission denied", str(path))
        real_unlink(path, missing_ok=missing_ok)

    first = node()

    async def scenario():
        request_kill(request, "operator", T0)
        await until(lambda: first.runtime.risk.killed)
        with monkeypatch.context() as patched:
            patched.setattr(Path, "unlink", unlink)
            with pytest.raises(PermissionError):
                first.reset_kill_switch(by="chat:alice")
        assert first.runtime.risk.killed
        assert read_state(tmp_path / "vietquant-killswitch.json").armed

    asyncio.run(drive(first, scenario))
    request.unlink()  # removed by hand later: the state file still holds the kill
    with pytest.raises(NodeConfigError, match=r"kill switch is armed \(file: trigger file vietq"):
        asyncio.run(node().run_live(install_signal_handlers=False))


def test_an_unreadable_state_file_blocks_the_start(tmp_path):
    (tmp_path / "vietquant-killswitch.json").write_text("{broken")
    node = build_node(tmp_path, node_config(), FakeFeed([quote()]), **{"fake-broker": FakeBroker()})
    with pytest.raises(NodeConfigError, match="cannot be read"):
        asyncio.run(node.run_live(install_signal_handlers=False))


def test_kill_can_be_called_from_another_thread(tmp_path):
    broker = FakeBroker()
    node = build_node(tmp_path, node_config(), FakeFeed([quote(), 30.0]), **{"fake-broker": broker})

    async def scenario():
        await asyncio.to_thread(node.kill, "from a thread")
        await until(lambda: "cancel_all" in broker.calls)
        assert node.runtime.risk.kill_reason == "from a thread"

    asyncio.run(drive(node, scenario))


@pytest.mark.skipif(not hasattr(signal, "SIGUSR1"), reason="no SIGUSR1 on this platform")
def test_sigusr1_trips_the_switch(tmp_path):
    broker = FakeBroker()
    node = build_node(tmp_path, node_config(), FakeFeed([quote(), 30.0]), **{"fake-broker": broker})

    async def main():
        task = asyncio.create_task(node.run_live())  # installs SIGINT and SIGUSR1 handlers
        await until(lambda: node.runtime._started)
        signal.raise_signal(signal.SIGUSR1)
        await until(lambda: node.runtime.risk.killed)
        node.request_stop()
        return await asyncio.wait_for(task, 5)

    result = asyncio.run(main())
    assert result.kill_code == Code.SIGNAL and "SIGUSR1" in result.kill_reason
    assert "cancel_all" in broker.calls


def test_stale_market_data_trips_a_running_node(tmp_path):
    broker = FakeBroker()
    config = node_config(
        strategies=[{"name": "idle", "instruments": [HL]}],
        killswitch={"poll_s": 0.02, "stale_data_ms": 150},
    )
    node = build_node(tmp_path, config, FakeFeed([quote(), 30.0]), **{"fake-broker": broker})

    async def scenario():
        await until(lambda: node.runtime.risk.killed)
        assert node.runtime.kill_code == Code.STALE_DATA
        assert HL in node.runtime.risk.kill_reason

    asyncio.run(drive(node, scenario))


def test_a_feed_that_stays_away_trips_and_a_quick_reconnect_does_not(tmp_path):
    config = node_config(killswitch={"poll_s": 0.02, "disconnect_s": 0.15})
    broker = FakeBroker()
    silent = build_node(tmp_path, config, FakeFeed([quote(), 30.0]), **{"fake-broker": broker})

    async def trips():
        await until(lambda: silent.runtime.risk.killed)
        assert silent.runtime.kill_code == Code.DISCONNECTED

    asyncio.run(drive(silent, trips))

    quick = tmp_path / "quick"
    quick.mkdir()
    blip = build_node(
        quick,
        config,
        FakeFeed([quote(), 0.05, reconnect_marker(), 0.05, reconnect_marker(), 0.05]),
        **{"fake-broker": FakeBroker()},
    )
    assert not asyncio.run(blip.run_live(install_signal_handlers=False)).killed


def test_kill_before_the_node_runs_still_writes_the_state_and_blocks_orders(tmp_path):
    node = build_node(tmp_path, node_config(), FakeFeed([quote()]), **{"fake-broker": FakeBroker()})
    node.kill("early")
    assert node.runtime.risk.killed
    state = read_state(tmp_path / "vietquant-killswitch.json")
    assert state is not None and state.armed and state.reason == "early"


def test_a_kill_while_the_first_start_connects_is_not_erased_by_the_start(tmp_path):
    class KilledWhileConnecting(FakeBroker):
        async def connect(self):
            await super().connect()
            node.kill("halt during start")  # e.g. the API's halt while the venue connects

    node = build_node(
        tmp_path,
        node_config(),
        FakeFeed([quote(), 30.0]),
        **{"fake-broker": KilledWhileConnecting()},
    )
    assert not (tmp_path / "vietquant-killswitch.json").exists()  # the very first start

    async def scenario():
        assert node.runtime.risk.killed

    asyncio.run(drive(node, scenario))
    state = read_state(tmp_path / "vietquant-killswitch.json")
    assert state is not None and state.armed and state.reason == "halt during start"
    again = build_node(
        tmp_path, node_config(), FakeFeed([quote(), 0.05]), **{"fake-broker": FakeBroker()}
    )
    with pytest.raises(NodeConfigError, match=r"kill switch is armed \(manual: halt during start"):
        asyncio.run(again.run_live(install_signal_handlers=False))


def test_a_kill_request_made_while_the_venue_connects_stops_the_first_orders(tmp_path):
    class RequestedWhileConnecting(FakeBroker):
        async def connect(self):
            await super().connect()
            request_kill(tmp_path / "vietquant-kill", "operator", T0)  # `vietquant live kill`

    class BuysAtStart(Strategy):
        def on_start(self) -> None:
            self.submit(HL, "buy", D(1), "limit", D(90), "gtc")

    broker = RequestedWhileConnecting()
    node = build_node(tmp_path, node_config(), FakeFeed([quote(), 30.0]), **{"fake-broker": broker})
    node.runtime.add_strategy(BuysAtStart("s", [HL]))

    async def scenario():
        assert node.runtime.risk.killed and node.runtime.kill_code == Code.FILE
        await asyncio.sleep(0.05)  # a send would have reached the broker by now

    asyncio.run(drive(node, scenario))
    assert broker.submitted == []


class FlakyDisk:
    """Stands in for ``write_state`` of the node: fails with ENOSPC while ``full``."""

    def __init__(self) -> None:
        from vietquant.runtime.killswitch import write_state as real

        self.real = real
        self.full = False
        self.failures = 0

    def __call__(self, path, state) -> None:
        if self.full:
            self.failures += 1
            raise OSError(28, "No space left on device")
        self.real(path, state)


def test_a_kill_state_that_cannot_be_written_is_retried_while_the_node_runs(tmp_path, monkeypatch):
    disk = FlakyDisk()
    monkeypatch.setattr("vietquant.runtime.nodekill.write_state", disk)
    node = build_node(
        tmp_path, node_config(), FakeFeed([quote(), 30.0]), **{"fake-broker": FakeBroker()}
    )
    path = tmp_path / "vietquant-killswitch.json"

    async def scenario():
        disk.full = True
        node.kill("operator")
        await until(lambda: disk.failures >= 3)  # the kill and two supervision passes failed
        assert not read_state(path).armed  # the clear state of the first start
        disk.full = False
        await until(lambda: read_state(path).armed)  # while the node still runs

    result = asyncio.run(drive(node, scenario))
    errors = [e for e in result.logs if "cannot write the kill-switch state file" in e.message]
    assert len(errors) == 1 and errors[0].level == "error"  # once, not at every retry
    assert any("written on retry" in e.message for e in result.logs)
    again = build_node(
        tmp_path, node_config(), FakeFeed([quote()]), **{"fake-broker": FakeBroker()}
    )
    with pytest.raises(NodeConfigError, match="kill switch is armed"):
        asyncio.run(again.run_live(install_signal_handlers=False))


def test_the_shutdown_waits_until_the_kill_state_is_written(tmp_path, monkeypatch):
    disk = FlakyDisk()
    monkeypatch.setattr("vietquant.runtime.nodekill.write_state", disk)
    node = build_node(
        tmp_path, node_config(), FakeFeed([quote(), 30.0]), **{"fake-broker": FakeBroker()}
    )

    def operator_frees_the_disk(event: LogEvent) -> None:
        if "shutdown waits" in event.message:
            disk.full = False

    node.runtime.bus.subscribe(LogEvent, operator_frees_the_disk)

    async def scenario():
        disk.full = True
        node.kill("operator")
        await until(lambda: disk.failures >= 3)

    result = asyncio.run(drive(node, scenario))  # the disk stays full until the shutdown
    assert result.killed and read_state(tmp_path / "vietquant-killswitch.json").armed
    again = build_node(
        tmp_path, node_config(), FakeFeed([quote()]), **{"fake-broker": FakeBroker()}
    )
    with pytest.raises(NodeConfigError, match="kill switch is armed"):
        asyncio.run(again.run_live(install_signal_handlers=False))


def test_a_submit_in_flight_at_the_kill_is_cancelled_and_a_queued_one_is_refused(tmp_path):
    hl, bn, config = two_brokers()
    hl.submit_delay = 0.15
    node = build_node(
        tmp_path, config, FakeFeed([quote(), 30.0]), **{"hl-broker": hl, "bn-broker": bn}
    )

    async def scenario():
        rt = node.runtime
        landing = rt.submit_order("s", HL, Side.BUY, D("0.1"), "limit", D(90), "gtc")
        await asyncio.sleep(0.02)  # inside broker.submit, the order not at the venue yet
        queued = rt.submit_order("s", HL, Side.BUY, D("0.1"), "limit", D(90), "gtc")
        node.kill("operator")
        await until(lambda: rt.oms.get(queued).state is S.REJECTED)
        assert "kill switch" in rt.oms.get(queued).reason
        await until(lambda: rt.oms.get(landing).state is S.CANCELED)
        # the second pass runs once the submit has settled, maybe after the order's own cancel
        await until(lambda: hl.calls.count("cancel_all") == 2)
        assert not hl.resting
        assert [r.client_order_id for r in hl.submitted] == [landing]  # the queued one never left

    asyncio.run(drive(node, scenario))


def test_no_second_cancel_pass_when_nothing_was_in_flight(tmp_path):
    hl, bn, config = two_brokers()
    node = build_node(
        tmp_path, config, FakeFeed([quote(), 30.0]), **{"hl-broker": hl, "bn-broker": bn}
    )

    async def scenario():
        node.kill("operator")
        await until(lambda: "cancel_all" in hl.calls)
        await asyncio.sleep(0.1)
        assert hl.calls.count("cancel_all") == 1

    asyncio.run(drive(node, scenario))


class LostReply(FakeBroker):
    """A submit whose reply is lost: the order may be at the venue, the node cannot tell."""

    async def submit(self, order):
        self.calls.append(f"submit:{order.client_order_id}")
        self.submitted.append(order)
        raise UnknownOutcome("HTTP 503")

    def acknowledge(self, order, *, stream=True):
        """The order rests at the venue after all; ``stream``: the venue also reports it on its
        stream (else only its open-order list shows it)."""
        accepted = venue_order(
            order.instrument,
            order.client_order_id,
            "V7",
            side=order.side,
            quantity=str(order.quantity),
            price=str(order.price),
            ts=time.time_ns(),
        )
        self.resting[order.client_order_id] = accepted
        if stream:
            self._out.put_nowait(accepted)


def test_an_order_reported_working_after_the_kill_is_cancelled(tmp_path):
    broker = LostReply()
    node = build_node(tmp_path, node_config(), FakeFeed([quote(), 30.0]), **{"fake-broker": broker})

    async def scenario():
        rt = node.runtime
        cid = rt.submit_order("s", HL, Side.BUY, D("0.1"), "limit", D(90), "gtc")
        await until(lambda: broker.submitted)
        await asyncio.sleep(0.02)  # the send's outcome is unknown, nothing rests yet
        node.kill("operator")
        await until(lambda: "cancel_all" in broker.calls)  # found nothing to cancel
        broker.acknowledge(broker.submitted[0])  # the request had got through after all
        await until(lambda: rt.oms.get(cid).state is S.CANCELED)
        assert broker.resting == {}
        assert broker.calls.count(f"cancel:{cid}") == 1

    result = asyncio.run(drive(node, scenario))
    assert any(
        "is working at the venue while the kill switch is armed" in e.message for e in result.logs
    )


def on_demand_reconcile(**extra):
    return node_config(reconcile={"interval_s": 0, "confirmations": 1}, **extra)


def test_a_lost_send_that_only_a_reconcile_snapshot_lists_after_the_kill_is_cancelled_once(
    tmp_path,
):
    broker = LostReply()
    node = build_node(
        tmp_path, on_demand_reconcile(), FakeFeed([quote(), 30.0]), **{"fake-broker": broker}
    )

    async def scenario():
        rt = node.runtime
        cid = rt.submit_order("s", HL, Side.BUY, D("0.1"), "limit", D(90), "gtc")
        await until(lambda: broker.submitted)
        node.kill("operator")
        await until(lambda: "cancel_all" in broker.calls)  # found nothing to cancel
        broker.acknowledge(broker.submitted[0], stream=False)
        await node.reconcile_now()  # the venue's open orders list the send
        await until(lambda: rt.oms.get(cid).state is S.CANCELED)
        await node.reconcile_now()
        assert broker.resting == {}
        assert broker.calls.count(f"cancel:{cid}") == 1

    result = asyncio.run(drive(node, scenario))
    assert not any(e.data.get("state") == "adopted_while_killed" for e in result.logs)


def test_an_order_the_node_never_sent_found_after_the_kill_is_left_alone_and_logged_once(
    tmp_path,
):
    broker = FakeBroker()
    node = build_node(
        tmp_path, on_demand_reconcile(), FakeFeed([quote(), 30.0]), **{"fake-broker": broker}
    )

    async def scenario():
        rt = node.runtime
        node.kill("operator")
        await until(lambda: "cancel_all" in broker.calls)
        now = time.time_ns()
        by_hand = venue_order(HL, "web_7", "V900", ts=now)  # placed in the venue's web page
        no_id = venue_order(HL, "", "V901", side=Side.SELL, price="110", ts=now)
        broker.resting.update({"web_7": by_hand, "V901": no_id})
        await node.reconcile_now()
        await node.reconcile_now()  # already tracked: no second warning
        assert rt.oms.get("web_7").external and rt.oms.get("EXT-V901").external
        broker._out.put_nowait(  # the hand-placed order fills partly: a report of it working
            FillEvent(
                ts_event=now,
                ts_init=now,
                client_order_id="web_7",
                instrument=HL,
                side=Side.BUY,
                price=D(100),
                quantity=D("0.4"),
                trade_id="T-hand",
            )
        )
        await until(lambda: rt.oms.get("web_7").state is S.PARTIALLY_FILLED)
        await asyncio.sleep(0.02)  # a cancel would be on its way by now
        assert set(broker.resting) == {"web_7", "V901"}
        assert not any(c.startswith("cancel:") for c in broker.calls)

    result = asyncio.run(drive(node, scenario))
    warned = [e for e in result.logs if e.data.get("state") == "adopted_while_killed"]
    assert sorted(e.data["venue_order_id"] for e in warned) == ["V900", "V901"]
    assert all(e.level == "warning" for e in warned)
    assert any(f"venue order V900 on {HL}" in e.message for e in warned)
    assert all("the kill switch does not cancel it" in e.message for e in warned)


def flatten_node(tmp_path, hl, *, enforce=True, **extra):
    _, bn, config = two_brokers(
        hl=hl, config={"killswitch": {"poll_s": 0.02, "flatten": True}, **extra}
    )
    if enforce:
        enforcing(hl, bn)
    return build_node(
        tmp_path, config, FakeFeed([quote(), 30.0]), **{"hl-broker": hl, "bn-broker": bn}
    )


def test_flatten_cuts_a_position_over_the_broker_cap_into_lot_rounded_pieces(tmp_path):
    hl = FakeBroker("hl-broker", positions={HL: ("-2", "100")})
    hl.max_order_notional = D(100)  # the broker refuses whole any order worth more
    node = flatten_node(tmp_path, hl)

    async def scenario():
        await until(lambda: node.runtime.accounting.mark_of(HL) is not None)
        node.kill("operator")
        await until(lambda: hl.book[HL][0] == 0)
        pieces = [r for r in hl.submitted if r.tags.get("reduce_only") == "1"]
        assert [r.quantity for r in pieces] == [D("0.9"), D("0.9"), D("0.2")]
        assert all(r.side is Side.BUY and r.order_type == "market" for r in pieces)
        assert all(r.quantity * D(100) <= D(100) for r in pieces)
        assert all(node.runtime.oms.get(r.client_order_id).state is S.FILLED for r in pieces)

    result = asyncio.run(drive(node, scenario))
    assert not [log for log in result.logs if log.level == "error" and "flatten" in log.message]


def test_a_rejected_flatten_piece_stops_that_instrument_and_logs(tmp_path):
    class RefusesTheSecond(FakeBroker):
        async def submit(self, order):
            if len(self.submitted) >= 1:
                raise AdapterError("HTTP 400 insufficient margin")
            await super().submit(order)

    hl = RefusesTheSecond("hl-broker", positions={HL: ("2", "100")})
    node = flatten_node(tmp_path, hl, risk={"max_order_notional": "100"})

    async def scenario():
        await until(lambda: node.runtime.accounting.mark_of(HL) is not None)
        node.kill("operator")
        await asyncio.sleep(0.3)  # piece 1 fills, piece 2 is refused, piece 3 must not follow
        assert [r.quantity for r in hl.submitted] == [D("0.9")]  # no third piece
        assert hl.book[HL][0] == D("1.1")

    result = asyncio.run(drive(node, scenario))
    stopped = [log for log in result.logs if "stopped" in log.message]
    assert len(stopped) == 1 and stopped[0].level == "error" and HL in stopped[0].message
    assert "insufficient margin" in stopped[0].message


def test_flatten_is_one_piece_when_no_cap_or_no_price_is_known():
    rt = make_runtime(risk={"max_order_notional": "100"})
    assert rt.flatten_plan({HL: D(5)}) == [(HL, Side.SELL, D(5))]  # no mark yet
    assert make_runtime().flatten_plan({HL: D(-5)}) == [(HL, Side.BUY, D(5))]  # no cap


def test_a_reduce_only_exit_order_reaches_the_broker_tagged(tmp_path):
    from vietquant.adapters.base import is_reduce_only
    from vietquant.backtest.orders import OrderSpec

    hl = FakeBroker("hl-broker", positions={HL: ("2", "100")})
    node = flatten_node(tmp_path, hl)

    async def scenario():
        rt = node.runtime
        cid = rt.submit_order("s", HL, Side.SELL, D(1), spec=OrderSpec(reduce_only=True))
        await until(lambda: any(r.client_order_id == cid for r in hl.submitted))
        request = next(r for r in hl.submitted if r.client_order_id == cid)
        assert request.tags["reduce_only"] == "1" and is_reduce_only(request)

    asyncio.run(drive(node, scenario))


def test_the_cores_pass_their_own_selftest():
    from vietquant.runtime import killswitch, reconcile

    assert killswitch.selftest() == []
    assert reconcile.selftest() == []


# -- flatten only where the venue enforces reduce-only ------------------------------------------


def test_flatten_is_refused_where_the_broker_does_not_enforce_reduce_only(tmp_path):
    configured, asking = tmp_path / "configured", tmp_path / "asked"
    configured.mkdir()
    asking.mkdir()
    hl = FakeBroker("hl-broker", positions={HL: ("2", "100")})
    node = flatten_node(configured, hl, enforce=False)
    with pytest.raises(NodeConfigError, match="does not enforce reduce-only"):
        asyncio.run(node.run_live(install_signal_handlers=False))
    assert not hl.submitted  # refused before any order

    hl, bn, config = two_brokers(hl_positions={HL: ("2", "100")})
    feed = FakeFeed([quote(), 30.0])
    asked = build_node(asking, config, feed, **{"hl-broker": hl, "bn-broker": bn})

    async def scenario():
        await until(lambda: asked.runtime.accounting.mark_of(HL) is not None)
        with pytest.raises(NodeConfigError, match="does not enforce reduce-only"):
            asked.kill("close everything", flatten=True)
        assert asked.runtime.risk.killed  # unsafe flatten refused; the requested halt still holds
        await asyncio.sleep(0.1)
        assert not any(r.tags.get("reduce_only") for r in hl.submitted)
        assert hl.book[HL][0] == D(2)

    asyncio.run(drive(asked, scenario))


def test_a_flatten_asked_from_a_node_that_flattens_on_every_kill_closes_once(tmp_path):
    hl = FakeBroker("hl-broker", positions={HL: ("2", "100")})
    node = flatten_node(tmp_path, hl)

    async def scenario():
        await until(lambda: node.runtime.accounting.mark_of(HL) is not None)
        node.kill("flatten from chat", flatten=True)
        node.kill("flatten from chat again", flatten=True)
        await until(lambda: hl.book[HL][0] == 0)
        await asyncio.sleep(0.2)  # a second flatten would sell 2 more and leave the venue short
        pieces = [r for r in hl.submitted if r.tags.get("reduce_only") == "1"]
        assert [(r.side, r.quantity) for r in pieces] == [(Side.SELL, D(2))]
        assert hl.book[HL][0] == 0

    asyncio.run(drive(node, scenario))


class ThinBook(FakeBroker):
    """A market IOC order fills 2 and the venue cancels the rest."""

    async def submit(self, order):
        if order.order_type != "market":
            await super().submit(order)
            return
        self.calls.append(f"submit:{order.client_order_id}")
        self.submitted.append(order)
        now = time.time_ns()
        report = dict(side=order.side, quantity=str(order.quantity), price=None, ts=now)
        self._out.put_nowait(venue_order(HL, order.client_order_id, "V8", **report))
        held, price = self.book[HL]
        self.book[HL] = (held + order.side.sign * D(2), price)
        self._out.put_nowait(
            FillEvent(
                ts_event=now,
                ts_init=now,
                client_order_id=order.client_order_id,
                instrument=HL,
                side=order.side,
                price=D(100),
                quantity=D(2),
                trade_id="T-thin",
            )
        )
        self._out.put_nowait(
            venue_order(HL, order.client_order_id, "V8", state=S.CANCELED, **report)
        )


def test_a_flatten_order_that_fills_only_partly_logs_what_is_still_open(tmp_path):
    hl = ThinBook("hl-broker", positions={HL: ("5", "100")})
    node = flatten_node(tmp_path, hl)

    async def scenario():
        node.kill("operator")
        await until(lambda: any("flatten of" in e.message for e in node.result.logs))
        (flat,) = [r for r in hl.submitted if r.tags.get("reduce_only") == "1"]
        assert (flat.side, flat.quantity) == (Side.SELL, D(5))
        assert hl.book[HL][0] == D(3)

    result = asyncio.run(drive(node, scenario))
    (line,) = [e for e in result.logs if "flatten of" in e.message]
    assert line.level == "error"
    assert line.message == f"flatten of {HL} stopped: the IOC order filled 2 of 5; 3 still open"


class SlowCancelAll(FakeBroker):
    async def cancel_all(self, instrument=None):
        self.calls.append("cancel_all")
        await asyncio.sleep(0.2)


def test_a_flatten_waiting_on_its_cancels_sends_nothing_once_the_switch_is_re_armed(tmp_path):
    hl = SlowCancelAll("hl-broker", positions={HL: ("5", "100")})
    node = flatten_node(tmp_path, hl)

    async def scenario():
        node.kill("operator")
        await until(lambda: "cancel_all" in hl.calls)
        assert node.reset_kill_switch(by="cli:test", reason="false alarm")
        await until(lambda: any("flatten stopped" in e.message for e in node.result.logs))
        assert not any(r.tags.get("reduce_only") for r in hl.submitted)
        assert hl.book[HL][0] == D(5)

    asyncio.run(drive(node, scenario))


# -- per-node files, upgrade from shared files ------------------------------------------------


def test_two_named_nodes_in_one_directory_have_their_own_switch(tmp_path):
    a = killswitch_paths({"mode": "live", "name": "a"}, base_dir=tmp_path)
    b = killswitch_paths({"mode": "live", "name": "b"}, base_dir=tmp_path)
    assert a == (tmp_path / "vietquant-killswitch-a.json", tmp_path / "vietquant-kill-a")
    assert a[0] != b[0] and a[1] != b[1]
    shared = {"mode": "live", "name": "a", "killswitch": {"scope": "shared"}}
    assert killswitch_paths(shared, base_dir=tmp_path) == (
        tmp_path / "vietquant-killswitch.json",
        tmp_path / "vietquant-kill",
    )
    odd = killswitch_paths({"mode": "live", "name": "../x y"}, base_dir=tmp_path)
    assert odd[0] == tmp_path / "vietquant-killswitch-x_y.json"  # never outside the folder

    first = build_node(
        tmp_path, node_config(name="a"), FakeFeed([quote()]), **{"fake-broker": FakeBroker()}
    )
    second = build_node(
        tmp_path, node_config(name="b"), FakeFeed([quote()]), **{"fake-broker": FakeBroker()}
    )
    request_kill(a[1], "stop a only", T0)
    with pytest.raises(NodeConfigError, match="kill request file"):
        asyncio.run(first.run_live(install_signal_handlers=False))
    assert not asyncio.run(second.run_live(install_signal_handlers=False)).killed


def test_an_upgrade_keeps_a_switch_armed_in_the_old_shared_file(tmp_path):
    old = tmp_path / "vietquant-killswitch.json"
    write_state(old, KillState(True, Code.DAILY_LOSS, "set by an earlier version", T0))
    node = build_node(
        tmp_path, node_config(name="a"), FakeFeed([quote(), 30.0]), **{"fake-broker": FakeBroker()}
    )
    with pytest.raises(NodeConfigError, match="kill switch is armed .*shared by the directory"):
        asyncio.run(node.run_live(install_signal_handlers=False))
    assert node.reset_kill_switch(by="cli:ops", reason="account checked") is True
    assert not read_state(old).armed
    entry = json.loads((tmp_path / "vietquant-killswitch-a.audit.jsonl").read_text())
    assert (entry["by"], entry["code"]) == ("cli:ops", Code.DAILY_LOSS)

    async def scenario():  # an old script that touches the shared request file still stops it
        request_kill(tmp_path / "vietquant-kill", "old script", T0)
        await until(lambda: node.runtime.risk.killed)
        assert node.runtime.kill_code == Code.FILE

    asyncio.run(drive(node, scenario))


# -- unattended starts and the risk state across a restart ------------------------------------


def unattended(tmp_path, broker):
    return TradingNode(
        node_config(),
        base_dir=tmp_path,
        rules={"*": RULES},
        provider_factory=factory(FakeFeed([quote()]), **{"fake-broker": broker}),
        unattended=True,
    )


def test_unattended_restart_requires_an_authoritative_order_snapshot(tmp_path):
    broker = FakeBroker()
    broker.open_orders = None
    with pytest.raises(NodeConfigError, match="cannot verify open orders"):
        asyncio.run(unattended(tmp_path, broker).run_live(install_signal_handlers=False))
    assert not broker.submitted
    assert not (tmp_path / "vietquant-killswitch.json").exists()


def test_an_unattended_start_does_not_trade_an_account_whose_state_was_lost(tmp_path):
    holding = FakeBroker(positions={HL: ("1", "100")})
    with pytest.raises(NodeConfigError, match=UNATTENDED_REFUSAL):
        asyncio.run(unattended(tmp_path, holding).run_live(install_signal_handlers=False))
    assert not holding.submitted and not (tmp_path / "vietquant-killswitch.json").exists()

    # a person starts it to manage the position it holds; it leaves a clear state behind
    held = FakeBroker(positions={HL: ("1", "100")})
    person = build_node(tmp_path, node_config(), FakeFeed([quote()]), **{"fake-broker": held})
    assert not asyncio.run(person.run_live(install_signal_handlers=False)).killed
    state = read_state(tmp_path / "vietquant-killswitch.json")
    assert state is not None and not state.armed

    again = unattended(tmp_path, FakeBroker(positions={HL: ("1", "100")}))
    assert not asyncio.run(again.run_live(install_signal_handlers=False)).killed


def test_a_restart_keeps_the_daily_loss_window_instead_of_granting_a_fresh_budget():
    first = make_runtime(risk={"daily_loss_limit": "300"})
    first.accounting.seed(D(10_000))
    assert first.risk.daily_pnl() == 0  # the window opens at 10 000
    first.accounting.seed(D(9_800))
    assert first.risk.daily_pnl() == D(-200)
    saved = first.risk.daily_state()
    assert saved is not None

    fresh = make_runtime(risk={"daily_loss_limit": "300"})  # the restart, broker equity 9 600
    fresh.accounting.seed(D(9_600))
    assert fresh.risk.daily_pnl() == 0  # without the saved window the whole budget is back

    same_day = make_runtime(risk={"daily_loss_limit": "300"})
    same_day.accounting.seed(D(9_600))
    same_day.risk.restore_daily(saved)
    assert same_day.risk.daily_pnl() == D(9_600) - D(10_000)
    assert same_day.risk.on_account() is not None and same_day.risk.killed

    yesterday = (date.fromisoformat(saved["day"]) - timedelta(days=1)).isoformat()
    next_day = make_runtime(risk={"daily_loss_limit": "300"})
    next_day.accounting.seed(D(9_600))
    next_day.risk.restore_daily({**saved, "day": yesterday})
    assert next_day.risk.daily_pnl() == D(9_600) - D(9_800)  # the gap counts on the new day
    assert next_day.risk.on_account() is None
    with pytest.raises(ValueError, match="malformed"):
        next_day.risk.restore_daily({"day": "not a date", "start_equity": "1"})


def test_a_restarted_node_continues_the_daily_loss_window_of_its_risk_state_file(tmp_path):
    config = node_config(risk={"daily_loss_limit": "500"})
    node = build_node(tmp_path, config, FakeFeed([quote(), 30.0]), **{"fake-broker": FakeBroker()})

    async def opened():
        await until(lambda: node.runtime.risk.daily_state() is not None)

    asyncio.run(drive(node, opened))
    assert not node.runtime.risk.killed
    path = tmp_path / "vietquant-killswitch.risk.json"
    saved = json.loads(path.read_text())
    assert D(saved["daily"]["start_equity"]) == D(10_000)  # the broker's cash, no positions

    # earlier the same day the account was worth 11 000: the restart keeps that baseline
    saved["daily"].update(start_equity="11000", last_equity="11000")
    path.write_text(json.dumps(saved))
    again = build_node(tmp_path, config, FakeFeed([quote(), 30.0]), **{"fake-broker": FakeBroker()})

    async def tripped():
        await until(lambda: again.runtime.risk.killed)

    result = asyncio.run(drive(again, tripped))
    assert result.kill_code == Code.DAILY_LOSS  # 10 000 - 11 000 = -1 000 <= -500

    corrupt = tmp_path / "corrupt"
    corrupt.mkdir()
    (corrupt / "vietquant-killswitch.risk.json").write_text("{broken")
    blocked = build_node(corrupt, config, FakeFeed([quote()]), **{"fake-broker": FakeBroker()})
    with pytest.raises(NodeConfigError, match="risk state file .* cannot be read"):
        asyncio.run(blocked.run_live(install_signal_handlers=False))


def test_a_restart_waits_for_market_prices_before_it_checks_the_daily_loss(tmp_path):
    eth = "HYPERLIQUID:ETH"
    config = node_config(
        strategies=[{"name": "idle", "instruments": [HL, eth]}],
        risk={"daily_loss_limit": "500"},
        reconcile={"enabled": False},
    )

    def holding() -> FakeBroker:  # 1 BTC and 10 ETH bought at 100; ETH now trades at 170
        return FakeBroker(positions={HL: ("1", "100"), eth: ("10", "100")})

    first = build_node(
        tmp_path,
        config,
        FakeFeed([quote(eth, "169.9", "170.1"), 0.05, quote(), 30.0]),
        **{"fake-broker": holding()},
    )

    async def opened():
        await until(lambda: first.runtime.risk.daily_state() is not None)

    asyncio.run(drive(first, opened))
    saved = json.loads((tmp_path / "vietquant-killswitch.risk.json").read_text())
    assert D(saved["daily"]["start_equity"]) == D(10_700)  # cash 10 000 + 10 x (170 - 100)

    # the same day, the same prices; BTC's price arrives first, ETH's 50 ms later
    again = build_node(
        tmp_path,
        config,
        FakeFeed([quote(), 0.05, quote(eth, "169.9", "170.1"), 30.0]),
        **{"fake-broker": holding()},
    )

    async def both_marked():
        rt = again.runtime
        await until(lambda: rt.accounting.mark_of(eth) == D(170))
        await asyncio.sleep(0.05)
        assert not rt.risk.killed  # ETH valued at 100 would read as a loss of 700
        assert rt.risk.daily_pnl() == 0

    result = asyncio.run(drive(again, both_marked))
    assert not result.killed
    assert any(
        f"daily-loss check waits for a market price of {HL}, {eth}" in e.message
        for e in result.logs
    )
