"""Kill switch: the sans-IO triggers and state files, the runtime's automatic trips, and the
node's actions (cancel_all at every broker within one loop turn, flatten, state file, trigger
file, restart refusal).  Fake brokers, no network."""

from __future__ import annotations

import asyncio
import json
import signal
from decimal import Decimal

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

from vietquant.adapters.base import AdapterError
from vietquant.core.domain import Side
from vietquant.runtime.events import AccountEvent, FillEvent, OrderState, QuoteTick, TradeTick
from vietquant.runtime.kernel import Runtime
from vietquant.runtime.killswitch import (
    Code,
    KillConfig,
    KillMonitor,
    KillState,
    KillStateError,
    read_request,
    read_state,
    request_kill,
    reset,
    write_state,
)
from vietquant.runtime.node import TradingNode
from vietquant.runtime.nodeconfig import NodeConfigError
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
    m.on_market(HL, 300 * MS)
    m.rearm(570 * MS)  # a reset forgets the age of the event that tripped it
    assert m.check(571 * MS) is None


def test_a_lagging_event_trips_the_switch_through_the_runtime_even_when_it_just_arrived():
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
    now = T0 + 30 * MS
    late = QuoteTick(
        ts_event=now - 250 * MS,  # stamped 250 ms before it reached the node
        ts_init=now,
        instrument=HL,
        bid=D(99),
        bid_size=D(1),
        ask=D(101),
        ask_size=D(1),
    )
    rt.process([late])
    rt.check_kill_triggers()  # 0 ms of silence, but the data is 250 ms old
    assert rt.risk.killed and rt.kill_code == Code.STALE_DATA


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
    assert reset(state_file, trigger, T0) is None  # nothing was armed
    write_state(state_file, KillState(True, Code.RECONCILE, "drift", T0))
    request_kill(trigger, "stop", T0)
    previous = reset(state_file, trigger, T0 + NS)
    assert previous is not None and previous.reason == "drift" and not trigger.exists()
    after = read_state(state_file)
    assert after is not None and not after.armed
    assert after.code == Code.RECONCILE and after.details["reset_ts_ns"] == str(T0 + NS)
    assert reset(state_file, trigger, T0 + 2 * NS) is None  # already clear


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


def test_flatten_follows_the_cancels_with_reduce_only_ioc_orders(tmp_path):
    hl, bn, config = two_brokers(
        hl_positions={HL: ("2", "100")}, config={"killswitch": {"poll_s": 0.02, "flatten": True}}
    )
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
        assert hl.calls.count("cancel_all") == 2  # the second one found the order that landed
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


def flatten_node(tmp_path, hl, **extra):
    _, bn, config = two_brokers(
        hl=hl, config={"killswitch": {"poll_s": 0.02, "flatten": True}, **extra}
    )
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
