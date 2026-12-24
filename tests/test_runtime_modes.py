"""Node modes (paper, testnet, live), the live-mode refusal list, perpetual margin awareness,
several brokers in one node, and the diagnostics the node reports.  Fake brokers, no network."""

from __future__ import annotations

import asyncio
import os
from decimal import Decimal
from pathlib import Path

import pytest
from test_runtime_reconcile import (
    BN,
    HL,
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
)

from vietquant import diagnostics as diag
from vietquant.backtest.orders import OrderSpec
from vietquant.core.domain import Side
from vietquant.runtime.events import AccountEvent, FillEvent, OrderState, TimerEvent
from vietquant.runtime.kernel import Runtime
from vietquant.runtime.killswitch import read_state
from vietquant.runtime.node import TradingNode
from vietquant.runtime.nodeconfig import NodeConfigError, killswitch_paths
from vietquant.runtime.risk import RiskConfig
from vietquant.runtime.strategy import Strategy, register_strategy

D = Decimal
S = OrderState
NODE = "vietquant.runtime.node"
LIVE_RISK = {
    "max_position_by_instrument": {HL: "10"},
    "max_order_notional": "5000",
    "max_gross_exposure": "20000",
    "daily_loss_limit": "500",
}


class Idle(Strategy):
    name = "idle"


class Buyer(Strategy):
    """Buys one unit on its first quote."""

    name = "buyer"

    def __init__(self, strategy_id=None, instruments=()):
        super().__init__(strategy_id, instruments)
        self.sent = False

    def on_quote(self, event):
        if not self.sent:
            self.sent = True
            self.submit(event.instrument, "buy", 1)

    def on_fill(self, event):
        pass


@pytest.fixture(autouse=True, scope="module")
def _register_strategies():
    from vietquant.runtime import strategy as module

    register_strategy("idle", Idle)
    register_strategy("buyer", Buyer)
    yield
    module.STRATEGIES.pop("idle", None)
    module.STRATEGIES.pop("buyer", None)


@pytest.fixture
def diagnostics_on():
    was = diag.enabled()
    diag.enable()
    diag.reset()
    yield
    diag.reset()
    if not was:
        diag.disable()


def live_config(**risk):
    """A live-mode node config whose risk section is ``LIVE_RISK`` updated with ``risk``."""
    section = {**LIVE_RISK, **risk}
    return node_config(
        mode="live",
        i_understand_this_sends_real_orders=True,
        strategies=[{"name": "idle", "instruments": [HL]}],
        risk={k: v for k, v in section.items() if v is not None},
        killswitch={"stale_data_ms": 5000},
    )


def build(config, tmp_path: Path, feed=None, *, allow_live=False, **brokers):
    return TradingNode(
        config,
        base_dir=tmp_path,
        allow_live=allow_live,
        rules={"*": RULES},
        provider_factory=factory(feed or FakeFeed([quote()]), **brokers),
    )


# -- modes ---------------------------------------------------------------------------------------


def test_mode_must_be_one_of_the_four(tmp_path):
    with pytest.raises(NodeConfigError, match="backtest, paper, testnet or live"):
        build(node_config(mode="staging"), tmp_path)


def test_testnet_needs_a_broker_and_refuses_providers_that_send_real_orders(tmp_path):
    with pytest.raises(NodeConfigError, match="mode 'testnet' needs venue.type 'broker'"):
        build(node_config(venue={"type": "paper"}), tmp_path)
    with pytest.raises(NodeConfigError, match="venue.provider"):
        build(node_config(venue={}), tmp_path)  # the default venue of testnet is a broker
    real = FakeBroker(paper=False)
    node = build(node_config(), tmp_path, **{"fake-broker": real})
    with pytest.raises(NodeConfigError, match="sends real orders"):
        asyncio.run(node.run_live(install_signal_handlers=False))
    assert not real.submitted


def test_testnet_runs_on_a_paper_trading_broker_without_the_mainnet_switch(tmp_path, monkeypatch):
    monkeypatch.delenv("VIETQUANT_ALLOW_MAINNET", raising=False)
    broker = FakeBroker()
    config = node_config(strategies=[{"name": "buyer", "instruments": [HL]}])
    node = build(config, tmp_path, FakeFeed([quote(), 0.1]), **{"fake-broker": broker})
    result = asyncio.run(node.run_live(install_signal_handlers=False))
    assert result.mode == "testnet" and len(broker.submitted) == 1 and len(result.fills) == 1
    assert result.positions[0].quantity == D(1)
    state = read_state(tmp_path / "vietquant-killswitch.json")  # written clear at the first start
    assert state is not None and not state.armed  # no trip


def test_the_live_acknowledgement_is_refused_outside_live_mode(tmp_path):
    with pytest.raises(NodeConfigError, match="mode is 'testnet'"):
        build(node_config(i_understand_this_sends_real_orders=True), tmp_path)


@pytest.mark.parametrize("mode", ["paper", "testnet"])
def test_mainnet_is_only_reachable_in_live_mode(tmp_path, mode):
    venue = {"type": "broker", "provider": "fake-broker", "options": {"network": "mainnet"}}
    with pytest.raises(NodeConfigError, match="only allowed in mode 'live'"):
        build(node_config(mode=mode, venue=venue), tmp_path)


# -- live mode refuses to start without limits -------------------------------------------------


def test_live_mode_lists_everything_that_is_missing(tmp_path, monkeypatch):
    monkeypatch.delenv("VIETQUANT_ALLOW_MAINNET", raising=False)
    bare = node_config(
        mode="live",
        i_understand_this_sends_real_orders=True,
        strategies=[{"name": "idle", "instruments": [HL, BN]}],
    )
    with pytest.raises(NodeConfigError) as raised:
        build(bare, tmp_path, allow_live=True)
    message = str(raised.value)
    assert message.startswith("mode 'live' refuses to start; missing: ")
    for item in (
        "VIETQUANT_ALLOW_MAINNET=1",
        f"risk.max_position_by_instrument['{HL}']",
        f"risk.max_position_by_instrument['{BN}']",
        "risk.max_order_notional",
        "risk.max_gross_exposure",
        "risk.daily_loss_limit",
        "killswitch.stale_data_ms",
    ):
        assert item in message, item


@pytest.mark.parametrize(
    ("risk", "missing"),
    [
        ({"max_order_notional": None}, "risk.max_order_notional"),
        ({"max_gross_exposure": None}, "risk.max_gross_exposure"),
        ({"daily_loss_limit": None}, "risk.daily_loss_limit"),
        ({"max_position_by_instrument": None}, f"risk.max_position_by_instrument['{HL}']"),
        # a global max_position is not the explicit per-instrument limit live mode asks for
        (
            {"max_position": "5", "max_position_by_instrument": None},
            f"risk.max_position_by_instrument['{HL}']",
        ),
        ({"auto_kill_on_daily_loss": False}, "risk.auto_kill_on_daily_loss must not be false"),
    ],
)
def test_live_mode_reports_the_one_limit_that_is_missing(tmp_path, monkeypatch, risk, missing):
    monkeypatch.setenv("VIETQUANT_ALLOW_MAINNET", "1")
    with pytest.raises(NodeConfigError) as raised:
        build(live_config(**risk), tmp_path, allow_live=True)
    assert str(raised.value) == f"mode 'live' refuses to start; missing: {missing}"


def test_live_mode_needs_the_stale_data_trigger(tmp_path, monkeypatch):
    monkeypatch.setenv("VIETQUANT_ALLOW_MAINNET", "1")
    config = live_config()
    del config["killswitch"]
    with pytest.raises(NodeConfigError, match=r"missing: killswitch\.stale_data_ms"):
        build(config, tmp_path, allow_live=True)
    config["killswitch"] = {"disconnect_s": 5}  # another trigger does not stand in for it
    with pytest.raises(NodeConfigError, match=r"missing: killswitch\.stale_data_ms"):
        build(config, tmp_path, allow_live=True)


@pytest.mark.parametrize("value", ["true", "0", "", "yes"])
def test_only_the_exact_value_1_opens_the_mainnet_switch(tmp_path, monkeypatch, value):
    monkeypatch.setenv("VIETQUANT_ALLOW_MAINNET", value)
    with pytest.raises(NodeConfigError) as raised:
        build(live_config(), tmp_path, allow_live=True)
    assert str(raised.value) == (
        "mode 'live' refuses to start; missing: environment variable VIETQUANT_ALLOW_MAINNET=1"
    )
    monkeypatch.setenv("VIETQUANT_ALLOW_MAINNET", "1")
    node = build(live_config(), tmp_path, allow_live=True)
    assert node.mode == "live" and node.runtime.risk.config.daily_loss_limit == D(500)


def test_a_mainnet_broker_also_needs_its_own_order_cap(tmp_path, monkeypatch):
    monkeypatch.setenv("VIETQUANT_ALLOW_MAINNET", "1")
    config = live_config()
    config["venue"] = {
        "type": "broker",
        "provider": "fake-broker",
        "options": {"network": "mainnet"},
    }
    with pytest.raises(NodeConfigError, match="venue options.max_order_notional for 'fake-broker'"):
        build(config, tmp_path, allow_live=True)
    config["venue"]["options"]["max_order_notional"] = "1000"
    build(config, tmp_path, allow_live=True)


def test_live_mode_refuses_a_venue_position_already_beyond_the_limit(tmp_path, monkeypatch):
    monkeypatch.setenv("VIETQUANT_ALLOW_MAINNET", "1")
    broker = FakeBroker(paper=False, positions={HL: ("20", "100")})
    node = build(live_config(), tmp_path, allow_live=True, **{"fake-broker": broker})
    with pytest.raises(NodeConfigError, match="already holds 20 of HYPERLIQUID:BTC.*limit 10"):
        asyncio.run(node.run_live(install_signal_handlers=False))
    assert not broker.submitted and broker.closed


# -- perpetual margin and leverage -----------------------------------------------------------------


def account(equity: str, margin_used: str) -> AccountEvent:
    return AccountEvent(
        ts_event=T0,
        ts_init=T0,
        currency="USD",
        cash=D(equity),
        equity=D(equity),
        buying_power=D(equity),
        margin_used=D(margin_used),
    )


def test_max_margin_ratio_follows_the_venue_account_and_spares_reducing_orders():
    rt = make_runtime(risk={"max_margin_ratio": "0.5"})
    ok = rt.submit_order("s", HL, Side.BUY, D("0.1"))
    assert rt.oms.get(ok).state is S.SUBMITTED
    rt._on_venue_event(account("1000", "400"))
    assert rt.oms.get(rt.submit_order("s", HL, Side.BUY, D("0.1"))).state is S.SUBMITTED
    rt._on_venue_event(account("1000", "500"))  # at the limit: no new exposure
    refused = rt.oms.get(rt.submit_order("s", HL, Side.BUY, D("0.1")))
    assert refused.state is S.REJECTED and "margin used is 0.5000 of equity" in refused.reason
    reducing = rt.submit_order("s", HL, Side.SELL, D("0.1"), spec=OrderSpec(reduce_only=True))
    assert rt.oms.get(reducing).state is S.SUBMITTED
    rt._on_venue_event(account("-5", "50"))  # margin on nonpositive equity
    assert rt.risk.margin_ratio() == D("Infinity")


def test_max_leverage_limits_gross_exposure_over_equity():
    rt = make_runtime(risk={"max_leverage": "3"})
    first = rt.submit_order("s", HL, Side.BUY, D(250), "limit", D(100), "gtc")  # 2.5x of 10,000
    assert rt.oms.get(first).state is S.SUBMITTED
    rt._on_venue_event(
        FillEvent(
            ts_event=T0,
            ts_init=T0,
            client_order_id=first,
            instrument=HL,
            side=Side.BUY,
            price=D(100),
            quantity=D(250),
        )
    )
    assert rt.accounting.gross_exposure == D(25_000)
    too_much = rt.oms.get(rt.submit_order("s", HL, Side.BUY, D(100), "limit", D(100), "gtc"))
    assert too_much.state is S.REJECTED
    assert "leverage 3.5000" in too_much.reason and "max_leverage 3" in too_much.reason
    fits = rt.submit_order("s", HL, Side.BUY, D(40), "limit", D(100), "gtc")  # 2.9x
    assert rt.oms.get(fits).state is S.SUBMITTED
    spec = OrderSpec(reduce_only=True)
    exit_order = rt.submit_order("s", HL, Side.SELL, D(250), "limit", D(100), "gtc", spec=spec)
    assert rt.oms.get(exit_order).state is S.SUBMITTED  # reducing exposure is never refused


def test_risk_config_validates_the_new_limits():
    assert RiskConfig.from_dict({"max_leverage": "3", "max_margin_ratio": "0.8"}).max_leverage == 3
    for bad in ({"max_leverage": 0}, {"max_margin_ratio": "x"}, {"max_leverage": -1}):
        with pytest.raises(ValueError, match="risk.max_"):
            RiskConfig.from_dict(bad)
    rt = Runtime(rules={"*": RULES}, venue=StubVenue())
    assert rt.risk.position_limit(HL) is None
    limited = Runtime(
        rules={"*": RULES},
        venue=StubVenue(),
        risk=RiskConfig.from_dict({"max_position": "5", "max_position_by_instrument": {HL: "2"}}),
    )
    assert limited.risk.position_limit(HL) == D(2) and limited.risk.position_limit(BN) == D(5)


def test_reduce_only_skips_no_limit_on_a_broker_that_does_not_enforce_it(tmp_path):
    from dataclasses import replace

    ignores = FakeBroker("hl-broker")  # ProviderInfo.reduce_only is False
    enforces = FakeBroker("bn-broker")
    enforces.info = replace(enforces.info, reduce_only=True)
    node = build(
        multi_config(risk={"max_position": "1"}),
        tmp_path,
        FakeFeed([quote(), 30.0]),
        **{"hl-broker": ignores, "bn-broker": enforces},
    )
    exit_only = OrderSpec(reduce_only=True)

    async def scenario():
        rt = node.runtime
        flat = rt.submit_order("s", HL, Side.BUY, D(50), "limit", D(100), "gtc", spec=exit_only)
        refused = rt.oms.get(flat)
        assert refused.state is S.REJECTED
        assert refused.reason.startswith(f"reduce-only buy 50 exceeds the 0 of {HL} it can close")
        assert refused.reason.endswith("the venue does not enforce reduce-only")
        rt.submit_order("s", BN, Side.BUY, D(50), "limit", D(100), "gtc", spec=exit_only)
        await until(lambda: enforces.submitted)  # that broker refuses to open a position itself

    asyncio.run(drive(node, scenario))
    assert ignores.submitted == [] and [o.quantity for o in enforces.submitted] == [D(50)]


def test_reduce_only_orders_on_such_a_venue_share_the_position_they_close():
    rt = make_runtime()
    rt.risk.native_reduce_only = lambda _instrument: False
    bought = rt.submit_order("s", HL, Side.BUY, D("0.3"), "limit", D(100), "gtc")
    rt._on_venue_event(
        FillEvent(
            ts_event=T0,
            ts_init=T0,
            client_order_id=bought,
            instrument=HL,
            side=Side.BUY,
            price=D(100),
            quantity=D("0.3"),
            trade_id="T1",
        )
    )
    exit_only = OrderSpec(reduce_only=True)

    def sell(quantity: str) -> object:
        cid = rt.submit_order(
            "s", HL, Side.SELL, D(quantity), "limit", D(101), "gtc", spec=exit_only
        )
        return rt.oms.get(cid)

    first = sell("0.2")
    assert first.state is S.SUBMITTED
    second = sell("0.2")  # 0.3 held, 0.2 already on its way out: 0.1 left to close
    assert second.state is S.REJECTED
    assert "exceeds the 0.1 of" in second.reason and "working reduce-only 0.2" in second.reason
    told = f"cancel {first.client_order_id} first and send it once the venue confirms the cancel"
    assert second.reason.endswith(told)
    assert sell("0.1").state is S.SUBMITTED
    buy_back = rt.submit_order("s", HL, Side.BUY, D("0.1"), "limit", D(99), "gtc", spec=exit_only)
    assert rt.oms.get(buy_back).state is S.REJECTED  # nothing short to close


class SlowAckBroker(FakeBroker):
    """Answers every submit and cancel ``ack_s`` later; ``sent_at`` is when a submit arrived."""

    ack_s = 0.05 * float(os.environ.get("VIETQUANT_TEST_TIME_SCALE", "1"))

    def __init__(self) -> None:
        super().__init__()  # ProviderInfo.reduce_only is False
        self.sent_at: dict[str, float] = {}

    async def submit(self, order):
        self.sent_at[order.client_order_id] = asyncio.get_running_loop().time()
        await asyncio.sleep(self.ack_s)
        await super().submit(order)

    async def cancel(self, client_order_id: str) -> None:
        await asyncio.sleep(self.ack_s)
        await super().cancel(client_order_id)


def test_an_executor_stop_closes_within_two_round_trips_on_a_broker_without_reduce_only(
    tmp_path,
):
    from vietquant.backtest.executors import Barriers, CloseType, PositionConfig
    from vietquant.runtime.executors import RuntimeExecutorStrategy

    broker = SlowAckBroker()
    node = build(node_config(), tmp_path, FakeFeed([quote(), 30.0]), **{"fake-broker": broker})
    strategy = node.runtime.add_strategy(RuntimeExecutorStrategy("ex", [HL]))
    took: list[float] = []

    async def scenario():
        config = PositionConfig(HL, "buy", D(1), barriers=Barriers(take_profit=D("0.05")))
        executor = strategy.start(config)
        await until(lambda: any(o.order_type == "limit" for o in broker.resting.values()))
        asked = asyncio.get_running_loop().time()
        strategy.orchestrator.stop(strategy.port, executor.id)
        await until(lambda: executor.is_done)
        close = broker.submitted[-1]
        assert (close.order_type, close.side, close.quantity) == ("market", Side.SELL, D(1))
        took.append(broker.sent_at[close.client_order_id] - asked)
        assert executor.close_type is CloseType.EARLY_STOP and executor.warnings == []

    asyncio.run(drive(node, scenario))
    # the take profit's cancel (one round trip), then the close leaves at once
    assert broker.ack_s <= took[0] < 2 * broker.ack_s
    assert broker.book[HL][0] == 0 and broker.resting == {}


def test_an_executor_whose_cancel_is_never_confirmed_gives_up_and_logs_the_open_position():
    from vietquant.backtest.executors import Barriers, CloseType, PositionConfig
    from vietquant.runtime.events import BarEvent, LogEvent
    from vietquant.runtime.executors import RuntimeExecutorStrategy

    venue = StubVenue()  # answers nothing by itself
    rt = Runtime(rules={"*": RULES}, venue=venue, initial_cash=D(10_000))
    rt.risk.native_reduce_only = lambda _instrument: False
    strategy = rt.add_strategy(RuntimeExecutorStrategy("ex", [HL]))
    logs: list[LogEvent] = []
    rt.bus.subscribe(LogEvent, logs.append)
    rt.start(T0)
    config = PositionConfig(HL, "buy", D(1), barriers=Barriers(take_profit=D("0.05")))
    executor = strategy.start(config)
    entry = venue.submitted[0]
    venue.sink(
        FillEvent(
            ts_event=T0,
            ts_init=T0,
            client_order_id=entry.client_order_id,
            instrument=HL,
            side=Side.BUY,
            price=D(100),
            quantity=D(1),
            trade_id="T1",
        )
    )
    take_profit = venue.submitted[1].client_order_id
    strategy.orchestrator.stop(strategy.port, executor.id)
    for minute in range(1, 6):  # five bars: the cancel is asked again at each, then given up
        ts = T0 + minute * 60 * 10**9
        rt.process(
            [
                BarEvent(
                    ts_event=ts,
                    ts_init=ts,
                    instrument=HL,
                    interval="1m",
                    open=D(100),
                    high=D(100),
                    low=D(100),
                    close=D(100),
                    volume=D(1),
                )
            ]
        )
    assert venue.canceled == [take_profit] * 5 and len(venue.submitted) == 2  # no close sent
    assert executor.close_type is CloseType.FAILED and rt.accounting.quantity(HL) == D(1)
    (error,) = [e.message for e in logs if e.level == "error" and e.source == "ex"]
    assert error.startswith(f"executor {executor.id} failed with 1 {HL} still held: close order")


def test_live_start_warns_once_about_the_optional_limits_it_runs_without(tmp_path, monkeypatch):
    monkeypatch.setenv("VIETQUANT_ALLOW_MAINNET", "1")

    def advice(node: TradingNode) -> list[str]:
        return [
            f"{e.level}: {e.message}" for e in node.result.logs if "optional limits" in e.message
        ]

    (bare,) = advice(build(live_config(), tmp_path, allow_live=True))
    assert bare.startswith("warning: live trading without these optional limits: ")
    for name in (
        "risk.max_orders_per_second",
        "risk.max_open_orders or risk.max_open_orders_per_instrument",
        "risk.price_collar_bps",
        "risk.max_consecutive_rejects",
        "killswitch.reject_rate",
    ):
        assert name in bare, name
    (partial,) = advice(
        build(live_config(price_collar_bps="200", max_open_orders=4), tmp_path, allow_live=True)
    )
    assert "price_collar_bps" not in partial and "max_open_orders" not in partial
    assert "risk.max_orders_per_second" in partial
    complete = live_config(
        max_orders_per_second=5,
        max_open_orders_per_instrument=4,
        price_collar_bps="200",
        max_consecutive_rejects=3,
    )
    complete["killswitch"] = {"stale_data_ms": 5000, "reject_rate": 0.5}
    assert advice(build(complete, tmp_path, allow_live=True)) == []
    assert advice(build(node_config(), tmp_path)) == []  # testnet: no advice


# -- several brokers in one node -------------------------------------------------------------------


def multi_config(**overrides):
    return node_config(
        venue={
            "type": "broker",
            "brokers": [
                {"provider": "hl-broker", "venues": ["HYPERLIQUID"]},
                {"provider": "bn-broker", "venues": ["BINANCE_USDM"]},
            ],
        },
        **overrides,
    )


def test_orders_go_to_the_broker_that_serves_their_venue(tmp_path):
    hl, bn = FakeBroker("hl-broker", cash="4000"), FakeBroker("bn-broker", cash="6000")
    node = build(
        multi_config(), tmp_path, FakeFeed([quote(), 30.0]), **{"hl-broker": hl, "bn-broker": bn}
    )

    async def scenario():
        rt = node.runtime
        assert rt.accounting.cash == D(10_000)  # both accounts seed one ledger
        a = rt.submit_order("s", HL, Side.BUY, D("0.1"))
        b = rt.submit_order("s", BN, Side.SELL, D("0.2"))
        stray = rt.submit_order("s", "KRAKEN:BTC", Side.BUY, D("0.1"))
        await until(lambda: rt.oms.get(a).state is S.FILLED and rt.oms.get(b).state is S.FILLED)
        assert [o.instrument for o in hl.submitted] == [HL]
        assert [o.instrument for o in bn.submitted] == [BN]
        refused = rt.oms.get(stray)
        assert refused.state is S.REJECTED and "no broker serves venue 'KRAKEN'" in refused.reason

    result = asyncio.run(drive(node, scenario))
    assert hl.closed and bn.closed
    assert {p.instrument: p.quantity for p in result.positions} == {HL: D("0.1"), BN: D("-0.2")}


@pytest.mark.parametrize(
    ("venue", "message"),
    [
        (
            {
                "type": "broker",
                "provider": "a",
                "brokers": [{"provider": "a", "venues": ["X"]}],
            },
            "either provider/options or brokers",
        ),
        ({"type": "broker", "brokers": []}, "nonempty list"),
        ({"type": "broker", "brokers": [{"provider": "a"}]}, "missing keys"),
        (
            {
                "type": "broker",
                "brokers": [
                    {"provider": "a", "venues": ["X"]},
                    {"provider": "b", "venues": ["X", "Y"]},
                ],
            },
            r"\['X'\] already served",
        ),
    ],
)
def test_broker_list_is_validated(tmp_path, venue, message):
    with pytest.raises(NodeConfigError, match=message):
        build(node_config(venue=venue), tmp_path)


def test_the_funding_channel_is_a_valid_feed_channel(tmp_path):
    feeds = [{"provider": "fake-feed", "symbols": ["BTC"], "channels": ["quotes", "funding"]}]
    node = build(node_config(feeds=feeds), tmp_path, **{"fake-broker": FakeBroker()})
    asyncio.run(node.run_live(install_signal_handlers=False))


# -- configuration of the switch ------------------------------------------------------------


def test_killswitch_paths_default_for_testnet_and_live_only(tmp_path):
    state, trigger = killswitch_paths({"mode": "testnet"}, base_dir=tmp_path)
    assert (state, trigger) == (tmp_path / "vietquant-killswitch.json", tmp_path / "vietquant-kill")
    assert killswitch_paths({"mode": "paper"}, base_dir=tmp_path) == (None, None)
    custom = {"killswitch": {"state_file": "run/state.json", "trigger_file": "/tmp/stop-now"}}
    state, trigger = killswitch_paths({"mode": "paper", **custom}, base_dir=tmp_path)
    assert (state, trigger) == (tmp_path / "run" / "state.json", Path("/tmp/stop-now"))
    assert killswitch_paths({"mode": "live"}, base_dir=tmp_path, mode="paper") == (None, None)
    with pytest.raises(NodeConfigError, match="unknown keys"):
        killswitch_paths({"killswitch": {"nope": 1}}, base_dir=tmp_path)


def test_a_paper_node_with_a_state_file_records_its_trip(tmp_path):
    config = {
        "mode": "paper",
        "feeds": [{"provider": "fake-feed", "symbols": ["BTC"], "channels": ["quotes"]}],
        "killswitch": {"state_file": "state.json"},
    }
    node = build(config, tmp_path)
    node.kill("end of test")
    state = read_state(tmp_path / "state.json")
    assert state is not None and state.armed and state.reason == "end of test"


# -- diagnostics ----------------------------------------------------------------------------


def test_the_node_reports_latency_rejects_reconciliation_and_strategy_time(
    tmp_path, diagnostics_on
):
    broker = FakeBroker()
    holder: dict[str, TradingNode] = {}
    feed = FakeFeed(
        [
            quote(),
            0.1,
            lambda: broker.set_position(HL, "5"),  # somebody trades by hand
            reconnect_marker(),  # the reconnect triggers a reconciliation pass
            0.3,
            lambda: holder["node"].kill("diagnostics test"),
            0.05,
        ]
    )
    config = node_config(
        strategies=[{"name": "buyer", "id": "buyer-1", "instruments": [HL]}],
        reconcile={"interval_s": 0, "confirmations": 1, "policy": {"position_drift": "log"}},
    )
    node = holder["node"] = build(config, tmp_path, feed, **{"fake-broker": broker})
    broker.margin_used = D(25)
    asyncio.run(node.run_live(install_signal_handlers=False))
    snapshot = diag.snapshot()
    timings = {(t["component"], t["operation"]): t for t in snapshot["timings"]}
    counters = {(c["component"], c["metric"]): c["value"] for c in snapshot["counters"]}
    gauges = {(g["component"], g["metric"]): g for g in snapshot["gauges"]}

    assert timings[(NODE, "step")]["calls"] >= 1 and timings[(NODE, "step")]["layer"] == "engines"
    assert timings[(NODE, "strategy:buyer-1")]["calls"] >= 2  # its quote and its fill
    assert timings[(NODE, "submit_ack:HYPERLIQUID")]["calls"] == 1
    assert timings[(NODE, "cancel_all:fake-broker")]["calls"] == 1
    assert timings[("vietquant.runtime.reconcile", "check")]["calls"] >= 1
    assert counters[("vietquant.runtime.reconcile", "mismatch:position_drift")] >= 1
    assert counters[("vietquant.runtime.killswitch", "trigger:manual")] == 1
    assert counters[(NODE, "feed_reconnect")] == 1
    assert gauges[(NODE, "margin_used")]["last"] == 25.0


def test_strategy_callbacks_are_registered_untouched_while_diagnostics_are_off():
    was = diag.enabled()
    diag.disable()
    try:
        rt = Runtime(rules={"*": RULES}, venue=StubVenue())
        strategy = rt.add_strategy(Idle("idle", [HL]))
        (subscription,) = rt.bus._routes[(TimerEvent, None)]
        assert subscription.handler == strategy._timer_event  # no timing wrapper in the way
    finally:
        if was:
            diag.enable()
