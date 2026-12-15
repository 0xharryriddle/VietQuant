"""Runtime strategies: API contract, bar adapter, TWAP, market maker, registry."""

from __future__ import annotations

import subprocess
import sys
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from vietquant import layers
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.execution import BpsCommission
from vietquant.backtest.strategy import Context
from vietquant.backtest.strategy import Strategy as BarStrategy
from vietquant.core.domain import NS_PER_SECOND, Side, TimeInForce
from vietquant.data.bars import MarketData, synthetic_universe
from vietquant.markets.base import FeeSchedule, MarketRules, TickLadder, TradingCalendar
from vietquant.plugins import PluginError
from vietquant.runtime.events import (
    FillEvent,
    OrderEvent,
    OrderState,
    PositionEvent,
    QuoteTick,
    TimerEvent,
    TradeTick,
)
from vietquant.runtime.kernel import Runtime
from vietquant.runtime.node import TradingNode
from vietquant.runtime.nodeconfig import NodeConfigError
from vietquant.runtime.replay import bar_events
from vietquant.runtime.rules import rules_from_instrument
from vietquant.runtime.strategy import (
    STRATEGIES,
    BarStrategyAdapter,
    MarketMaker,
    Strategy,
    TwapExecutor,
    make_strategy,
    register_strategy,
    strategies,
)
from vietquant.runtime.venues.sim import SimulatedVenue

D = Decimal
A = "X:A"
SEC = NS_PER_SECOND


def rules(**kw) -> MarketRules:
    base = dict(
        id="t.strat",
        name="t",
        currency="USD",
        calendar=TradingCalendar("always", UTC, ()),
        ticks=TickLadder.flat("0.01"),
        fees=FeeSchedule(),
    )
    return MarketRules(**{**base, **kw})


def runtime(market=None, **kw) -> Runtime:
    market = market or rules()
    return Runtime(
        rules=lambda _i: market,
        venue=SimulatedVenue(lambda _i: market),
        initial_cash=D(100000),
        **kw,
    )


def quote(ts, bid="99.9", ask="100.1", size=1000, instrument=A) -> QuoteTick:
    return QuoteTick(
        ts_event=ts,
        ts_init=ts,
        instrument=instrument,
        bid=D(bid),
        bid_size=D(size),
        ask=D(ask),
        ask_size=D(size),
    )


class Recorder(Strategy):
    name = "recorder"

    def __init__(self, strategy_id=None, instruments=()):
        super().__init__(strategy_id, instruments)
        self.orders: list[OrderEvent] = []
        self.fills: list[FillEvent] = []
        self.timers: list[tuple[str, int]] = []
        self.instants: list[int] = []

    def on_order(self, event):
        self.orders.append(event)

    def on_fill(self, event):
        self.fills.append(event)

    def on_timer(self, event: TimerEvent):
        self.timers.append((event.name, event.ts_init))

    def on_instant(self, ts_ns):
        self.instants.append(ts_ns)


# -- Strategy API --------------------------------------------------------------------------------


def test_submit_validates_arguments_and_requires_a_runtime():
    loose = Recorder("loose", (A,))
    with pytest.raises(RuntimeError, match="not attached"):
        loose.submit(A, "buy", 1)
    rt = runtime()
    strat = rt.add_strategy(Recorder("r", (A,)))
    with pytest.raises(ValueError, match="duplicate strategy id"):
        rt.add_strategy(Recorder("r"))
    rt.start(0)
    with pytest.raises(TypeError, match="float"):
        strat.submit(A, "buy", 1.5)
    with pytest.raises(ValueError, match="side"):
        strat.submit(A, "hold", 1)
    with pytest.raises(ValueError, match="VENUE:SYMBOL"):
        strat.submit("AAPL", "buy", 1)
    with pytest.raises(ValueError, match="numeric"):
        strat.submit(A, "buy", "lots")
    with pytest.raises(ValueError, match="unknown data kinds"):
        strat.subscribe(A, ["candles"])
    with pytest.raises(RuntimeError, match="already attached"):
        strat._attach(rt)
    with pytest.raises(RuntimeError, match="before start"):
        rt.add_strategy(Recorder("late"))
    rt.process([quote(1)])
    cid = strat.submit(A, "BUY", "2", "MARKET", tif=TimeInForce.GTC)  # tolerant of case and enums
    assert [o.state for o in strat.orders if o.client_order_id == cid][-1] is OrderState.FILLED
    again = strat.submit(A, "buy", "2", "market", tif="gtc", client_order_id=cid)
    assert again == cid and len(strat.fills) == 1  # idempotent: nothing re-sent


def test_only_the_owner_sees_its_order_and_fill_events_and_cannot_cancel_foreign_orders():
    rt = runtime()
    one = rt.add_strategy(Recorder("one", (A,)))
    two = rt.add_strategy(Recorder("two", (A,)))
    rt.start(0)
    rt.process([quote(1)])
    cid = one.submit(A, "buy", 1, "limit", "90", "gtc")
    assert [o.client_order_id for o in one.orders] and not two.orders
    with pytest.raises(ValueError, match="another strategy"):
        two.cancel(cid)
    one.cancel(cid)
    assert one.orders[-1].state is OrderState.CANCELED
    one.cancel_all()  # nothing left: harmless


def test_timers_are_namespaced_per_strategy_and_on_instant_fires_once_per_timestamp():
    rt = runtime()
    one = rt.add_strategy(Recorder("one", (A,)))
    two = rt.add_strategy(Recorder("two", (A,)))
    rt.start(10 * SEC)
    one.set_timer("beat", 4 * SEC)
    two.set_timer("beat", 6 * SEC)
    one.set_alarm("once", 13 * SEC)
    rt.process([quote(10 * SEC), quote(10 * SEC, instrument="X:B")])  # one instant, two events
    rt.process([quote(15 * SEC)])
    assert one.timers == [("once", 13 * SEC), ("beat", 14 * SEC)]
    assert two.timers == []
    rt.process([quote(17 * SEC)])
    assert two.timers == [("beat", 16 * SEC)] and one.cancel_timer("beat")
    rt.stop()
    assert one.instants == [10 * SEC, 15 * SEC, 17 * SEC]  # once per timestamp, last one at stop


# -- bar adapter ---------------------------------------------------------------------------------


class Messy(BarStrategy):
    """Exercises limit, auction and cancel orders, records and fill callbacks."""

    name = "messy"

    def __init__(self):
        super().__init__()
        self.filled = 0
        self.ended = False

    def on_start(self, ctx: Context) -> None:
        self.filled = 0

    def on_bar(self, ctx: Context) -> None:
        for order in ctx.open_orders():
            if ctx.ts_ns - order.ts_ns > 3 * 86_400 * 10**9:
                ctx.cancel(order.id)
        closes = ctx.history("AAA", 2)
        step = len(ctx.history("AAA", 1000))
        ctx.record(step=float(step), equity=float(ctx.portfolio.equity))
        if step % 4 == 0 and len(closes) == 2:
            ctx.order("AAA", D(7), limit=closes[-1] * D("0.995"), tif=TimeInForce.GTC)
        if step % 9 == 0:
            ctx.order("BBB", D(5), type="ATO")
        if step % 9 == 5:
            ctx.order("BBB", D(-5), type="ATC")
        if step % 11 == 3:
            ctx.order("AAA", D(-3), tif=TimeInForce.IOC)

    def on_fill(self, ctx, fill):
        self.filled += 1

    def on_end(self, ctx):
        self.ended = True


def test_custom_bar_strategy_with_limits_auctions_cancels_and_records_matches_the_engine():
    instruments, bars = synthetic_universe(
        ["AAA", "BBB"],
        start=datetime(2025, 1, 1, tzinfo=UTC),
        periods=120,
        seed=4,
        jump_intensity=30.0,
    )
    expected_strategy = Messy()
    expected = run_backtest(
        MarketData.from_bars(bars),
        instruments,
        expected_strategy,
        BacktestConfig(initial_cash=D(50000), cost=BpsCommission(D(3))),
    )
    assert expected.fills and expected_strategy.ended
    market = {
        f"SIM:{s}": rules_from_instrument("SIM", i, currency="USD", commission_bps=D(3))
        for s, i in instruments.items()
    }
    rt = Runtime(
        rules=market,
        venue=SimulatedVenue(market.__getitem__, max_leverage=D(1)),
        initial_cash=D(50000),
    )
    mine = Messy()
    adapter = rt.add_strategy(BarStrategyAdapter(mine, instruments=["SIM:AAA", "SIM:BBB"]))
    rt.run(bar_events(bars))
    got = [
        (f.instrument[4:], f.side, f.quantity, f.price, f.liquidity, f.ts_init)
        for f in rt.cache.fills()
    ]
    want = [
        (
            f.symbol,
            f.side,
            f.quantity,
            f.price,
            "maker" if f.liquidity.value == "maker" else "taker",
            f.ts_ns,
        )
        for f in expected.fills
    ]
    assert len(got) == len(want)
    for (sym, side, qty, price, liq, ts), (esym, eside, eqty, eprice, eliq, ets) in zip(
        got, want, strict=True
    ):
        assert (sym, side, qty, price, ts) == (esym, eside, eqty, eprice, ets)
        assert liq in (eliq, "auction")  # runtime labels auction fills explicitly
    assert any(f.liquidity == "auction" for f in rt.cache.fills())
    assert [e for _, e in rt.equity_curve] == list(expected.equity)
    assert adapter.records == expected.records
    assert mine.filled == expected_strategy.filled and mine.ended


def test_bar_adapter_needs_instruments_with_unique_symbols():
    with pytest.raises(ValueError, match="at least one instrument"):
        BarStrategyAdapter(Messy(), instruments=[])
    with pytest.raises(ValueError, match="unique"):
        BarStrategyAdapter(Messy(), instruments=["A:X", "B:X"])


def test_bar_strategy_only_sees_bars_delivered_so_far():
    seen: list[tuple[int, int]] = []

    class Spy(BarStrategy):
        name = "spy"

        def on_bar(self, ctx):
            seen.append((ctx.ts_ns, len(ctx.history("AAA", 10_000))))

    instruments, bars = synthetic_universe(
        ["AAA"], start=datetime(2025, 1, 1, tzinfo=UTC), periods=6, seed=1
    )
    market = {
        f"SIM:{s}": rules_from_instrument("SIM", i, currency="USD") for s, i in instruments.items()
    }
    rt = Runtime(rules=market, venue=SimulatedVenue(market.__getitem__), initial_cash=D(1000))
    rt.add_strategy(BarStrategyAdapter(Spy(), instruments=["SIM:AAA"]))
    rt.run(bar_events(bars))
    assert [n for _, n in seen] == [1, 2, 3, 4, 5, 6]  # exactly the bars up to now


# -- TWAP ----------------------------------------------------------------------------------------


def test_twap_slices_evenly_in_lots_and_reports_the_unsent_remainder():
    market = rules(lot_size=D(5))
    rt = runtime(market)
    twap = rt.add_strategy(
        TwapExecutor("twap", [A], instrument=A, quantity="97", duration_s=50, slices=5)
    )
    logs = []
    from vietquant.runtime.events import LogEvent

    rt.bus.subscribe(LogEvent, logs.append)
    events = [quote(t * SEC) for t in range(0, 61, 5)]
    rt.run(events)
    fills = rt.cache.fills()
    assert [f.quantity for f in fills] == [D(15), D(20), D(20), D(20), D(20)]
    assert [f.ts_init for f in fills] == [0, 10 * SEC, 20 * SEC, 30 * SEC, 40 * SEC]
    assert twap.done and twap.sent == D(95) and twap.filled == D(95)
    assert any("unsent remainder 2" in log.message for log in logs)
    assert rt.accounting.quantity(A) == D(95)


def test_twap_limit_slices_sit_at_the_touch_moved_through_by_the_offset():
    rt = runtime()
    twap = rt.add_strategy(
        TwapExecutor(
            "twap",
            [A],
            instrument=A,
            side="buy",
            quantity="4",
            duration_s=2,
            slices=2,
            order_type="limit",
            limit_offset_bps="10",
            tif="gtc",
        )
    )
    rt.run([quote(0, ask="100.1"), quote(1 * SEC, ask="100.1"), quote(3 * SEC, ask="100.1")])
    prices = {o.price for o in rt.oms.orders()}
    assert prices == {D("100.21")}  # 100.1 * 1.001 = 100.2001 rounded through to the tick
    assert twap.done and twap.sent == D(4)


def test_twap_rejects_bad_parameters():
    for kwargs, message in (
        ({"quantity": "0"}, "quantity"),
        ({"slices": 0}, "slices"),
        ({"duration_s": -1}, "duration_s"),
        ({"order_type": "ioc"}, "order_type"),
        ({"side": "hold"}, "side"),
    ):
        with pytest.raises(ValueError, match=message):
            TwapExecutor(instrument=A, **{"quantity": "1", **kwargs})
    with pytest.raises(ValueError, match="needs an instrument"):
        TwapExecutor(quantity="1")


# -- market maker ----------------------------------------------------------------------------------


def test_market_maker_quotes_around_mid_on_the_tick_grid_and_replaces_them():
    rt = runtime()
    mm = rt.add_strategy(
        MarketMaker(
            "mm",
            [A],
            instrument=A,
            half_spread_bps="20",
            quote_size="2.7",
            max_position="10",
            refresh_s=1,
        )
    )
    rt.start(0)
    rt.process([quote(0, bid="99.99", ask="100.01")])  # mid 100.00
    rt.process([quote(int(1.5 * SEC), bid="99.99", ask="100.01")])  # first requote fired at 1.0s
    live = {o.side: o for o in rt.oms.open_orders()}
    assert {s: (o.price, o.quantity) for s, o in live.items()} == {
        Side.BUY: (D("99.80"), D(2)),  # 100 * (1 - 0.002) = 99.8; size rounded down to lots
        Side.SELL: (D("100.20"), D(2)),
    }
    first = {o.client_order_id for o in rt.oms.open_orders()}
    rt.process([quote(int(1.9 * SEC), bid="100.09", ask="100.11")])  # mid 100.10, no crossing
    rt.process([quote(int(2.5 * SEC), bid="100.09", ask="100.11")])  # the 2.0s refresh used it
    now = {o.client_order_id: o for o in rt.oms.open_orders()}
    assert not first & set(now)  # old quotes were canceled, not left behind
    assert {o.price for o in now.values()} == {D("99.89"), D("100.31")}
    assert mm.quotes_sent == 4


def test_market_maker_skews_against_inventory_and_respects_position_limits():
    rt = runtime()
    rt.accounting.seed(
        D(100000),
        [
            PositionEvent(
                ts_event=0,
                ts_init=0,
                instrument=A,
                quantity=D(5),
                average_price=D(100),
                settled=D(5),
            )
        ],
    )
    rt.add_strategy(
        MarketMaker(
            "mm",
            [A],
            instrument=A,
            half_spread_bps="20",
            quote_size="1",
            max_position="5",
            skew_bps_per_unit="10",
            refresh_s=1,
        )
    )
    rt.start(0)
    rt.process([quote(0, bid="99", ask="101")])
    rt.process([quote(int(1.2 * SEC), bid="99", ask="101")])
    live = {o.side: o for o in rt.oms.open_orders()}
    assert Side.BUY not in live  # already at max_position: no more buying
    # fair = 100 * (1 - 5 * 10bps) = 99.5; ask = 99.5 * 1.002 = 99.699 -> 99.70
    assert live[Side.SELL].price == D("99.70") and live[Side.SELL].quantity == D(1)


def test_market_maker_never_offers_more_than_it_holds_where_shorting_is_forbidden():
    rt = runtime(rules(allow_short=False))
    rt.add_strategy(MarketMaker("mm", [A], instrument=A, quote_size="1", refresh_s=1))
    rt.start(0)
    rt.process([quote(0)])
    rt.process([quote(int(1.2 * SEC))])
    assert {o.side for o in rt.oms.open_orders()} == {Side.BUY}


def test_market_maker_waits_for_a_price_and_validates_parameters():
    rt = runtime()
    mm = rt.add_strategy(MarketMaker("mm", [A], instrument=A, refresh_s=1))
    rt.start(0)
    rt.process(
        [TradeTick(ts_event=2 * SEC, ts_init=2 * SEC, instrument="X:OTHER", price=D(1), size=D(1))]
    )
    assert mm.quotes_sent == 0 and rt.oms.open_orders() == []
    for kwargs, message in (
        ({"half_spread_bps": 0}, "positive"),
        ({"quote_size": -1}, "positive"),
        ({"refresh_s": 0}, "refresh_s"),
        ({"half_spread_bps": 1.5}, "float"),
    ):
        with pytest.raises((ValueError, TypeError), match=message):
            MarketMaker(instrument=A, **kwargs)


# -- registry ------------------------------------------------------------------------------------


def test_registry_builds_runtime_and_bar_strategies_and_explains_failures():
    mm = make_strategy("market_maker", {"instrument": A}, strategy_id="m1")
    assert isinstance(mm, MarketMaker) and mm.id == "m1" and mm.instruments == (A,)
    bar = make_strategy("bar:sma_crossover", {"fast": 3, "slow": 9}, instruments=["SIM:AAA"])
    assert isinstance(bar, BarStrategyAdapter) and bar.id == "bar:sma_crossover"
    assert bar.bar_strategy.params["fast"] == 3
    with pytest.raises(ValueError, match="unknown strategy"):
        make_strategy("nope")
    with pytest.raises(ValueError, match="invalid parameters for market_maker"):
        make_strategy("market_maker", {"instrument": A, "bogus": 1})
    with pytest.raises(ValueError):
        make_strategy("bar:sma_crossover", {"fast": 9, "slow": 3}, instruments=["SIM:AAA"])
    with pytest.raises(ValueError, match="already taken"):
        register_strategy("market_maker", MarketMaker)
    with pytest.raises(ValueError, match="runtime Strategy"):
        register_strategy("x", int)  # type: ignore[arg-type]
    assert {"market_maker", "twap_executor"} <= set(STRATEGIES)


def test_unused_callbacks_are_not_subscribed():
    rt = runtime()

    class OnlyQuotes(Strategy):
        name = "oq"

        def on_quote(self, event):
            pass

    rt.add_strategy(OnlyQuotes("oq", (A,)))
    assert rt.bus.handlers_for(QuoteTick, A) >= 1
    assert rt.bus.handlers_for(TradeTick, A) == 0  # nothing overridden for trades


# -- the runtime_strategies slot -----------------------------------------------------------------


class BuyFirstBar(Strategy):
    name = "buy_first_bar"

    def __init__(self, strategy_id=None, instruments=(), *, qty="1"):
        super().__init__(strategy_id, instruments)
        self.qty, self.sent = qty, False

    def on_bar(self, event):
        if not self.sent:
            self.sent = True
            self.submit(event.instrument, "buy", self.qty, "market", None, "gtc")


def node_config(name, params=None):
    return {
        "mode": "backtest",
        "account": {"currency": "USD", "initial_cash": "100000"},
        "replay": {
            "synthetic": {
                "symbols": ["AAA"],
                "periods": 12,
                "seed": 3,
                "start": "2024-01-02T00:00:00+00:00",
                "interval": "1d",
            }
        },
        "venue": {"type": "sim"},
        "strategies": [{"name": name, "params": params or {}}],
    }


def _built_in_names() -> list[str]:
    return [i.name for i in strategies.describe() if i.source == "builtin" and i.enabled]


def test_runtime_strategies_slot_lists_the_built_ins_without_importing_them():
    code = (
        "import sys; from vietquant import layers; s = layers.slot('runtime_strategies'); "
        "print(s.names(), [i.target for i in s.describe()][0], "
        "[m for m in ('vietquant.runtime.executors', 'vietquant.runtime.webhook', "
        "'vietquant.rl.runtime_env', 'vietquant.runtime.cross_venue') if m in sys.modules])"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    names = [
        "algo_executor",
        "cross_venue_maker",
        "market_maker",
        "rl_policy",
        "twap_executor",
        "webhook",
    ]
    assert out.stdout.strip() == f"{names} vietquant.runtime.executors:AlgoExecutor []"
    assert layers.slot("runtime_strategies") is strategies
    assert strategies.group == "vietquant.runtime_strategies"
    # other test modules register strategies in this process, so compare the built-ins only
    assert _built_in_names() == names and set(names) <= set(STRATEGIES)
    assert STRATEGIES["twap_executor"] is TwapExecutor
    assert STRATEGIES.get("nope") is None and "bar:sma_crossover" not in STRATEGIES
    from vietquant.runtime.executors import AlgoExecutor
    from vietquant.runtime.webhook import WebhookStrategy

    assert strategies.get("algo_executor") is AlgoExecutor
    assert strategies.get("webhook") is WebhookStrategy


def test_a_plugged_in_runtime_strategy_trades_from_a_node_config(monkeypatch):
    monkeypatch.setattr(layers, "_session", {})
    layers.plug("runtime_strategies", "buy_first_bar", BuyFirstBar)
    try:
        assert STRATEGIES["buy_first_bar"] is BuyFirstBar
        built = make_strategy("buy_first_bar", {"qty": "5"}, instruments=["SIM:AAA"])
        assert isinstance(built, BuyFirstBar) and built.qty == "5"
        result = TradingNode(node_config("buy_first_bar", {"qty": "7"})).run()
        assert [(f.side, f.quantity) for f in result.fills] == [(Side.BUY, D(7))]
        with pytest.raises(ValueError, match="already taken"):
            register_strategy("buy_first_bar", BuyFirstBar)
    finally:
        layers.unplug("runtime_strategies", "buy_first_bar")
    with pytest.raises(NodeConfigError, match="unknown strategy 'buy_first_bar'"):
        TradingNode(node_config("buy_first_bar"))


def test_register_strategy_and_the_strategies_table_write_to_the_slot():
    register_strategy("buy_first_bar", BuyFirstBar)
    assert "buy_first_bar" in strategies.names() and "buy_first_bar" in STRATEGIES
    assert STRATEGIES.pop("buy_first_bar", None) is BuyFirstBar
    assert STRATEGIES.pop("buy_first_bar", None) is None
    assert "buy_first_bar" not in strategies.known()
    with pytest.raises(KeyError):
        del STRATEGIES["market_maker"]
    with pytest.raises(ValueError, match="already taken"):
        register_strategy("bar:mine", BuyFirstBar)


def test_a_switched_off_runtime_strategy_is_refused(monkeypatch):
    monkeypatch.setattr(layers, "_session", {})
    off = ("market_maker", "webhook", "rl_policy")
    for name in off:
        layers.disable("runtime_strategies", name)
    try:
        assert _built_in_names() == ["algo_executor", "cross_venue_maker", "twap_executor"]
        assert "market_maker" not in STRATEGIES
        for name in off:
            with pytest.raises(ValueError, match="switched off"):
                make_strategy(name, {"instrument": A})
            with pytest.raises(NodeConfigError, match="switched off"):
                TradingNode(node_config(name))
        bar = make_strategy("bar:buy_and_hold", instruments=["SIM:AAA"])
        assert isinstance(bar, BarStrategyAdapter)
    finally:
        for name in off:
            layers.enable("runtime_strategies", name)
    assert isinstance(make_strategy("market_maker", {"instrument": A}), MarketMaker)
    assert TradingNode(node_config("bar:sma_crossover", {"fast": 2, "slow": 5})).run().events == 12


@pytest.mark.parametrize("value", [BarStrategy, MarketMaker(instrument=A), make_strategy])
def test_only_runtime_strategy_classes_plug_into_the_slot(value):
    with pytest.raises(PluginError, match="Strategy subclass"):
        layers.plug("runtime_strategies", "not_a_strategy", value)
    with pytest.raises(PluginError, match="already defined"):
        layers.plug("runtime_strategies", "rl_policy", BuyFirstBar)
    assert "not_a_strategy" not in strategies.known()
