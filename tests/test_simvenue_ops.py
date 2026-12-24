"""Runtime ops wiring: risk extras, protection locks, notifications, broker modify / link."""

from __future__ import annotations

import asyncio
import json
from decimal import Decimal

import pytest
from test_ops_notify import Server
from test_runtime_node import RULES
from test_runtime_sim import A, D, Probe, market_rules, quote, trade

from vietquant.backtest.orders import OrderSpec
from vietquant.core.domain import ContingencyKind, Side
from vietquant.runtime.clock import SimClock
from vietquant.runtime.events import LogEvent, OrderState, QuoteTick
from vietquant.runtime.kernel import Runtime
from vietquant.runtime.node import TradingNode
from vietquant.runtime.nodeconfig import NodeConfigError
from vietquant.runtime.protections import ProtectionHook
from vietquant.runtime.risk import RiskConfig
from vietquant.runtime.strategy import Strategy, register_strategy
from vietquant.runtime.venues import BrokerVenue
from vietquant.runtime.venues.sim import SimulatedVenue

S = OrderState


def runtime(risk=None, **kw):
    rules = market_rules()
    rt = Runtime(
        rules=lambda _i: rules,
        venue=SimulatedVenue(lambda _i: rules),
        initial_cash=D(1_000_000),
        risk=RiskConfig.from_dict(risk) if risk is not None else None,
        **kw,
    )
    probe = Probe()
    rt.add_strategy(probe)
    rt.bus.subscribe(LogEvent, probe.logs.append)
    rt.start(0)
    return rt, probe


def order(rt, side, qty, kind="market", price=None, tif="gtc"):
    return rt.submit_order("probe", A, side, D(qty), kind, None if price is None else D(price), tif)


# ------------------------------------------------------------------ risk extras


def test_max_open_orders_counts_working_orders_not_the_one_being_checked():
    rt, probe = runtime({"max_open_orders": 2})
    rt.process([quote(1, bid="10", bid_size=500, ask="10.1")])
    ids = [order(rt, Side.BUY, 1, "limit", "9.9") for _ in range(3)]
    assert [probe.states(i)[-1] for i in ids] == [S.ACCEPTED, S.ACCEPTED, S.REJECTED]
    assert "max_open_orders 2" in rt.oms.get(ids[2]).reason
    rt.cancel_order(ids[0], "probe")  # a slot frees up
    assert probe.states(order(rt, Side.BUY, 1, "limit", "9.9"))[-1] is S.ACCEPTED


def test_max_open_orders_per_instrument():
    rt, probe = runtime({"max_open_orders_per_instrument": 1})
    rt.process([quote(1, bid="10", bid_size=500, ask="10.1")])
    first = order(rt, Side.BUY, 1, "limit", "9.9")
    second = order(rt, Side.BUY, 1, "limit", "9.8")
    assert probe.states(first)[-1] is S.ACCEPTED and probe.states(second)[-1] is S.REJECTED
    assert "per-instrument" in rt.oms.get(second).reason


def test_price_collar_limits_distance_from_the_last_price():
    rt, probe = runtime({"price_collar_bps": "100"})  # 1 %
    far = order(rt, Side.BUY, 1, "limit", "9.00")
    assert probe.states(far)[-1] is S.REJECTED and "no reference price" in rt.oms.get(far).reason
    rt.process([trade(1, "10")])
    near = order(rt, Side.BUY, 1, "limit", "9.91")
    far = order(rt, Side.BUY, 1, "limit", "9.89")
    assert probe.states(near)[-1] is S.ACCEPTED
    assert probe.states(far)[-1] is S.REJECTED and "100 bps" in rt.oms.get(far).reason
    assert probe.states(order(rt, Side.BUY, 1, "market"))[-1] is not S.REJECTED  # no price


def test_max_position_by_instrument_overrides_the_default():
    rt, probe = runtime({"max_position": "100", "max_position_by_instrument": {A: "5"}})
    rt.process([quote(1, bid="10", bid_size=500, ask="10.1", ask_size=500)])
    assert probe.states(order(rt, Side.BUY, 5))[-1] is S.FILLED
    over = order(rt, Side.BUY, 1)
    assert probe.states(over)[-1] is S.REJECTED and "max_position 5" in rt.oms.get(over).reason


def test_risk_config_rejects_bad_new_keys():
    with pytest.raises(ValueError, match="max_open_orders"):
        RiskConfig.from_dict({"max_open_orders": 0})
    with pytest.raises(ValueError, match="price_collar_bps"):
        RiskConfig.from_dict({"price_collar_bps": "x"})
    with pytest.raises(ValueError, match="max_position_by_instrument"):
        RiskConfig.from_dict({"max_position_by_instrument": [1]})


# ------------------------------------------------------------------ protections in a node run


class RoundTripper(Strategy):
    """Quote 1: buy 2; quote 2: sell 2 (closes the trade); quotes 3, 4: buy again."""

    name = "round_tripper"

    def __init__(self, strategy_id, instruments, params=None):
        super().__init__(strategy_id, instruments)
        self.n = 0
        self.ids: list[str] = []

    def on_quote(self, event):
        self.n += 1
        side = Side.SELL if self.n == 2 else Side.BUY
        self.ids.append(self.submit(event.instrument, side, 2))


register_strategy("round_tripper_simvenue", RoundTripper)


def _tape():
    return [
        QuoteTick(
            ts_event=t,
            ts_init=t,
            instrument="FAKE:A",
            bid=D("99.9"),
            bid_size=D(100),
            ask=D("100.1"),
            ask_size=D(100),
        )
        for t in (1_000, 2_000, 3_000, 4_000)
    ]


def _node(**extra):
    cfg = {
        "mode": "backtest",
        "strategies": [{"name": "round_tripper_simvenue", "instruments": ["FAKE:A"]}],
        **extra,
    }
    return TradingNode(cfg, rules={"*": RULES}, events=_tape())


def test_a_cooldown_protection_blocks_the_reentry_in_a_node_run():
    node = _node(protections=[{"method": "CooldownPeriod", "stop_duration": "1h"}])
    result = node.run()
    rt = node.runtime
    first, close, again, last = rt.strategies[0].ids
    assert rt.oms.get(first).state is S.FILLED and rt.oms.get(close).state is S.FILLED
    for cid in (again, last):
        blocked = rt.oms.get(cid)
        assert blocked.state is S.REJECTED and "CooldownPeriod" in blocked.reason
    assert len(result.fills) == 2
    assert [lock.protection for lock in rt.protections.manager.locks] == ["CooldownPeriod"]


def test_without_protections_the_same_run_trades_on():
    node = _node()
    result = node.run()
    assert len(result.fills) == 4 and node.runtime.protections is None


def test_a_stop_out_arms_a_stoploss_guard_via_the_order_type():
    rules = market_rules()
    hook = ProtectionHook(
        [{"method": "StoplossGuard", "lookback": "1d", "trade_limit": 1, "stop_duration": "1h"}]
    )
    rt = Runtime(
        rules=lambda _i: rules,
        venue=SimulatedVenue(lambda _i: rules),
        initial_cash=D(1_000_000),
        protections=hook,
    )
    probe = Probe()
    rt.add_strategy(probe)
    rt.start(0)
    rt.process([quote(1, bid="10", bid_size=500, ask="10", ask_size=500)])
    order(rt, Side.BUY, 10)
    rt.submit_order(
        "probe", A, Side.SELL, D(10), "STOP", None, "gtc", spec=OrderSpec(trigger_price=D("9"))
    )
    rt.process([trade(2, "8.5")])  # the stop fires at a loss
    blocked = order(rt, Side.BUY, 1)  # locks are evaluated when an entry is checked
    assert probe.states(blocked)[-1] is S.REJECTED and "StoplossGuard" in rt.oms.get(blocked).reason
    assert [lock.protection for lock in hook.manager.locks] == ["StoplossGuard"]


def test_protection_config_errors_name_the_field():
    with pytest.raises(NodeConfigError, match="protections"):
        _node(protections=[{"method": "Nope"}])
    with pytest.raises(NodeConfigError, match="protections"):
        _node(protections=[])


# ------------------------------------------------------------------ notifications


def _webhook_events(server, **extra):
    node = _node(
        notify={
            "channels": [{"type": "webhook", "url_env": "VQ_TEST_HOOK"}],
            "rate_limit": {"limit": 100, "window_s": 60},
            **extra.pop("notify", {}),
        },
        **extra,
    )
    node.run()
    return node, [json.loads(r["raw"]) for r in server.requests]


def test_the_notifier_receives_fill_events_on_a_local_server(monkeypatch):
    server = Server()
    try:
        monkeypatch.setenv("VQ_TEST_HOOK", server.base + "/hook")
        _, bodies = _webhook_events(server)
    finally:
        server.close()
    fills = [b for b in bodies if b["event"] == "fill"]
    assert len(fills) == 4
    assert fills[0]["data"]["symbol"] == "FAKE:A" and fills[0]["data"]["side"] == "buy"
    assert fills[0]["data"]["quantity"] == "2" and fills[0]["data"]["price"] == "100.1"
    assert fills[1]["data"]["side"] == "sell" and fills[1]["data"]["price"] == "99.9"


def test_rejections_locks_and_the_kill_switch_are_notified(monkeypatch):
    server = Server()
    try:
        monkeypatch.setenv("VQ_TEST_HOOK", server.base + "/hook")
        node, _ = _webhook_events(
            server,
            # delivered in the caller: the kill switch below comes after the run closed it
            notify={"settings": {"fill": "off"}, "background": False},
            protections=[{"method": "CooldownPeriod", "stop_duration": "1h"}],
        )
        node.runtime.kill_switch("test")
        events = [json.loads(r["raw"])["event"] for r in server.requests]
    finally:
        server.close()
    assert events.count("reject") == 2 and events.count("lock") == 1
    assert events[-1] == "kill_switch" and "fill" not in events


def test_notify_config_errors_name_the_field():
    with pytest.raises(NodeConfigError, match="notify"):
        _node(notify={"bogus": 1})


# ------------------------------------------------------------------ broker venue modify / link


class _Broker:
    def __init__(self, capable):
        self.calls = []
        if capable:
            self.modify = self._modify
            self.link_orders = self._link

    async def _modify(self, cid, **kw):
        self.calls.append(("modify", cid, kw))

    async def _link(self, kind, ids, group):
        self.calls.append(("link", kind, ids, group))


def test_broker_venue_maps_modify_and_link_to_broker_capabilities():
    async def main():
        broker = _Broker(capable=True)
        venue = BrokerVenue(broker)
        assert venue.supports_modify and venue.supports_link
        venue.connect(lambda e: None, SimClock(), None)
        venue.modify("c1", price=D("10"))
        venue.link(ContingencyKind.OCO, ["a", "b"], "g")
        await asyncio.gather(*list(venue._tasks))
        return broker.calls

    calls = asyncio.run(main())
    assert calls[0] == ("modify", "c1", {"price": D("10"), "quantity": None, "trigger_price": None})
    assert calls[1] == ("link", ContingencyKind.OCO, ["a", "b"], "g")


def test_broker_venue_refuses_clearly_without_the_capability():
    venue = BrokerVenue(_Broker(capable=False))
    assert not venue.supports_modify and not venue.supports_link
    with pytest.raises(NotImplementedError, match="amendments"):
        venue.modify("c1", price=Decimal(1))
    with pytest.raises(NotImplementedError, match="contingent"):
        venue.link(ContingencyKind.OCO, ["a"], "g")


def test_runtime_refuses_modify_and_link_on_a_broker_without_them():
    rules = market_rules()
    rt = Runtime(rules=lambda _i: rules, venue=BrokerVenue(_Broker(capable=False)))
    rt.add_strategy(Probe())
    managed, _ = rt.oms.create(
        instrument=A,
        side=Side.BUY,
        quantity=D(1),
        order_type="limit",
        price=D(1),
        time_in_force="gtc",
        strategy_id="probe",
        ts=0,
    )
    assert rt.modify_order(managed.client_order_id, price=D(2)) is False
    with pytest.raises(NotImplementedError):
        rt.link_orders("probe", ContingencyKind.OCO, [managed.client_order_id], "g")


def test_venue_config_takes_queue_latency_and_consumption_models():
    venue = {
        "queue": {"model": "prob", "fn": "power2", "n": 2},
        "latency": {"model": "constant", "entry_ns": 100, "response_ns": 50},
        "consume_liquidity": True,
        "stop_latency_ns": 10,
        "queue_unit": "1",
    }
    node = _node(venue=venue)
    result = node.run()
    assert len(result.fills) == 3  # the last order is still in flight when the data ends
    assert node.runtime.venue.consume_liquidity and node.runtime.venue.stop_latency_ns == 10
    with pytest.raises(NodeConfigError, match="either latency"):
        _node(venue={"latency": {"model": "constant"}, "latency_ns": 5})
    with pytest.raises(NodeConfigError, match="unknown latency"):
        _node(venue={"latency": {"model": "warp"}})
