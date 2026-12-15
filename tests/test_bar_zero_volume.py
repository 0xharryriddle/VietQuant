"""XS-8: a bar with volume 0 (a suspended ticker carried forward) fills nothing unless
``fill_zero_volume`` is set; the bar engine, the runtime bar path and the node config agree."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal as D

import pytest
from test_audit_engine_fills import SYM, Script

from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.execution import BarExecutionModel
from vietquant.core.domain import Bar, Instrument, Side, to_ns
from vietquant.data.bars import MarketData
from vietquant.markets.base import MarketRules, TickLadder, TradingCalendar
from vietquant.runtime.events import BarEvent, LogEvent, OrderState
from vietquant.runtime.kernel import Runtime
from vietquant.runtime.node import TradingNode
from vietquant.runtime.nodeconfig import NodeConfigError
from vietquant.runtime.strategy import Strategy, register_strategy
from vietquant.runtime.venues.sim import SimulatedVenue

START = datetime(2026, 3, 2, tzinfo=UTC)
VOLUMES = (1000, 0, 0, 800, 800)  # a halt on the second and third bar


def _bars(volumes=VOLUMES):
    return [
        Bar(
            SYM,
            to_ns(START + timedelta(days=i)),
            D(100 + i),
            D(105 + i),
            D(95 + i),
            D(100 + i),
            D(v),
        )
        for i, v in enumerate(volumes)
    ]


def _run(plan, volumes=VOLUMES, **config):
    cfg = BacktestConfig(initial_cash=D(1_000_000), **config)
    return run_backtest(
        MarketData.from_bars(_bars(volumes)),
        {SYM: Instrument(SYM, tick_size=D("0.01"))},
        Script(plan),
        cfg,
    )


def test_the_bar_engine_does_not_fill_on_a_zero_volume_bar_by_default():
    result = _run({0: lambda c: c.order(SYM, D(10))})
    # bar 1 and 2 are halted: the GTC market order waits and trades at the open of bar 3
    assert [(f.ts_ns, f.price, f.quantity) for f in result.fills] == [
        (to_ns(START + timedelta(days=3)), D(103), D(10))
    ]


def test_fill_zero_volume_restores_the_old_fill_on_the_halted_bar():
    result = _run({0: lambda c: c.order(SYM, D(10))}, fill_zero_volume=True)
    assert [(f.ts_ns, f.price) for f in result.fills] == [
        (to_ns(START + timedelta(days=1)), D(101))
    ]


def test_a_limit_order_touched_on_a_halted_bar_waits_too():
    plan = {0: lambda c: c.order(SYM, D(10), limit=D(99))}  # bar 1's low is 96: touched
    result = _run(plan)
    assert [f.ts_ns for f in result.fills] == [to_ns(START + timedelta(days=3))]
    assert _run(plan, fill_zero_volume=True).fills[0].ts_ns == to_ns(START + timedelta(days=1))


def test_a_day_order_lapses_on_the_halted_bar_instead_of_filling():
    plan = {0: lambda c: c.order(SYM, D(10), tif="day")}
    assert not _run(plan).fills
    assert len(_run(plan, fill_zero_volume=True).fills) == 1


def test_the_model_default_and_the_participation_cap_are_unchanged_for_traded_bars():
    model = BarExecutionModel()
    assert model.fill_zero_volume is False
    bar = _bars()[0]
    from vietquant.core.domain import Order, OrderType

    order = Order(1, SYM, Side.BUY, D(10), OrderType.MARKET, ts_ns=bar.ts_ns)
    fill = model.execute(order, D(10), bar, Instrument(SYM, tick_size=D("0.01")))
    assert fill is not None and fill.quantity == D(10)


# -- the runtime bar path -----------------------------------------------------------------------


def _event(day: int, volume: int) -> BarEvent:
    ts = to_ns(START + timedelta(days=day))
    return BarEvent(
        ts_event=ts,
        ts_init=ts,
        instrument="X:A",
        interval="1d",
        open=D(100 + day),
        high=D(105 + day),
        low=D(95 + day),
        close=D(100 + day),
        volume=D(volume),
    )


def _rules() -> MarketRules:
    return MarketRules(
        id="t.bars",
        name="t",
        currency="USD",
        calendar=TradingCalendar("always", UTC, ()),
        ticks=TickLadder.flat("0.01"),
    )


class _Probe(Strategy):
    name = "probe"

    def __init__(self) -> None:
        super().__init__("probe", ("X:A",))
        self.fills: list = []
        self.states: list = []

    def on_fill(self, event):
        self.fills.append(event)

    def on_order(self, event):
        self.states.append(event.state)


def _runtime_fills(**model):
    rules = _rules()
    venue = SimulatedVenue(
        lambda _i: rules, bar_model=BarExecutionModel(**model) if model else None
    )
    rt = Runtime(rules=lambda _i: rules, venue=venue, initial_cash=D(1_000_000))
    probe = rt.add_strategy(_Probe())
    rt.start(0)
    rt.process([_event(0, 1000)])
    rt.submit_order("probe", "X:A", Side.BUY, D(10), "market", None, "gtc")
    for day, volume in enumerate(VOLUMES[1:], start=1):
        rt.process([_event(day, volume)])
    return [(f.ts_event, f.price) for f in probe.fills]


def test_the_runtime_bar_path_skips_the_halted_bars_too():
    assert _runtime_fills() == [(to_ns(START + timedelta(days=3)), D(103))]
    assert _runtime_fills(fill_zero_volume=True) == [(to_ns(START + timedelta(days=1)), D(101))]


class _BarBuyer(Strategy):
    name = "zero_volume_buyer"

    def __init__(self, strategy_id=None, instruments=()):
        super().__init__(strategy_id, instruments)
        self.sent = False
        self.fills: list = []

    def on_bar(self, event):
        if not self.sent:
            self.sent = True
            self.submit(event.instrument, "buy", "10", "market", None, "gtc")

    def on_fill(self, event):
        self.fills.append(event)


@pytest.fixture
def _registered():
    from vietquant.runtime import strategy as module

    register_strategy("zero_volume_buyer", _BarBuyer)
    yield
    module.STRATEGIES.pop("zero_volume_buyer", None)


def _node_fills(venue):
    cfg = {
        "mode": "backtest",
        "account": {"initial_cash": "1000000"},
        "venue": {"type": "sim", **venue},
        "strategies": [{"name": "zero_volume_buyer", "instruments": ["X:A"]}],
    }
    node = TradingNode(
        cfg, rules={"*": _rules()}, events=[_event(d, v) for d, v in enumerate(VOLUMES)]
    )
    return [f.price for f in node.run().fills]


def test_the_node_config_opts_in_with_venue_fill_zero_volume(_registered):
    assert _node_fills({}) == [D(103)]
    assert _node_fills({"fill_zero_volume": False}) == [D(103)]
    assert _node_fills({"fill_zero_volume": True}) == [D(101)]
    with pytest.raises(NodeConfigError, match="fill_zero_volume"):
        _node_fills({"fill_zero_volume": "yes"})


def test_unfilled_orders_are_not_reported_as_filled():
    rules = _rules()
    rt = Runtime(
        rules=lambda _i: rules, venue=SimulatedVenue(lambda _i: rules), initial_cash=D(1000)
    )
    probe = rt.add_strategy(_Probe())
    rt.start(0)
    rt.process([_event(0, 1000)])
    rt.submit_order("probe", "X:A", Side.BUY, D(1), "market", None, "gtc")
    rt.process([_event(1, 0)])
    assert OrderState.FILLED not in probe.states and not probe.fills


def test_the_lab_config_opts_in_with_execution_fill_zero_volume():
    from vietquant import lab

    assert lab.backtest_config({}, [SYM]).fill_zero_volume is False
    on = lab.backtest_config({"execution": {"fill_zero_volume": True}}, [SYM])
    assert on.fill_zero_volume is True
    with pytest.raises(lab.LabConfigError, match="fill_zero_volume"):
        lab.backtest_config({"execution": {"fill_zero_volume": "yes"}}, [SYM])


# -- loud and safe: counts, one warning, and "no volume data" ------------------------------------


BUY = {0: lambda c: c.order(SYM, D(10))}


def test_refused_attempts_are_counted_per_symbol_and_warned_once_in_the_result():
    result = _run(BUY)
    assert result.zero_volume_refused == {SYM: 2}  # bars 1 and 2
    assert result.volume_unknown == ()
    lines = [w for w in result.warnings if "volume 0" in w]
    assert len(lines) == 1 and SYM in lines[0] and "fill_zero_volume" in lines[0]
    assert "2 fill attempt(s)" in lines[0]
    out = result.to_dict()
    assert out["zero_volume_refused"] == {SYM: 2} and "volume_unknown" not in out


def test_the_lab_summary_carries_the_counts():
    from vietquant import lab

    instruments = {SYM: Instrument(SYM, tick_size=D("0.01"))}
    summary = lab.summarize(_run(BUY), instruments)
    assert summary["zero_volume"] == {"refused": {SYM: 2}, "volume_unknown": []}
    assert any("fill_zero_volume" in w for w in summary["warnings"])
    clean = lab.summarize(_run(BUY, fill_zero_volume=True), instruments)
    assert "zero_volume" not in clean


def test_opting_in_leaves_no_count_and_no_warning():
    result = _run(BUY, fill_zero_volume=True)
    assert result.zero_volume_refused == {} and result.volume_unknown == ()
    assert not any("volume" in w for w in result.warnings)


def test_bars_that_never_show_volume_keep_filling_with_one_warning():
    """``Bar`` cannot tell "no volume data" from "zero volume": an instrument that never showed
    positive volume trades as before and says so."""
    result = _run(BUY, volumes=(0, 0, 0, 0, 0))
    assert [f.ts_ns for f in result.fills] == [to_ns(START + timedelta(days=1))]
    assert result.zero_volume_refused == {} and result.volume_unknown == (SYM,)
    lines = [w for w in result.warnings if "volume" in w]
    assert len(lines) == 1 and SYM in lines[0] and "fill_zero_volume" in lines[0]
    assert result.to_dict()["volume_unknown"] == [SYM]


def test_volume_counts_as_shown_only_after_the_first_positive_bar():
    # bar 1 is zero before any volume was seen (unknown: fills); the halt later is refused
    early = _run(BUY, volumes=(0, 0, 500, 0, 0))
    assert [f.ts_ns for f in early.fills] == [to_ns(START + timedelta(days=1))]
    assert early.volume_unknown == (SYM,)
    late = _run({2: lambda c: c.order(SYM, D(10))}, volumes=(0, 0, 500, 0, 0))
    assert not late.fills and late.zero_volume_refused == {SYM: 2}


def _runtime(volumes, **model):
    rules = _rules()
    venue = SimulatedVenue(lambda _i: rules, bar_model=BarExecutionModel(**model))
    rt = Runtime(rules=lambda _i: rules, venue=venue, initial_cash=D(1_000_000))
    probe = rt.add_strategy(_Probe())
    logs = []
    rt.bus.subscribe(LogEvent, logs.append)
    rt.start(0)
    rt.process([_event(0, volumes[0])])
    rt.submit_order("probe", "X:A", Side.BUY, D(10), "market", None, "gtc")
    for day, volume in enumerate(volumes[1:], start=1):
        rt.process([_event(day, volume)])
    return venue, probe, [e for e in logs if e.level == "warning"]


def test_the_runtime_counts_refusals_and_warns_once():
    venue, probe, warnings = _runtime(VOLUMES)
    assert venue.zero_volume() == {"refused": {"A": 2}, "volume_unknown": []}
    assert len(warnings) == 1 and "fill_zero_volume" in warnings[0].message
    assert "(A: 1)" in warnings[0].message and warnings[0].data == {"symbols": "A"}
    assert len(probe.fills) == 1


def test_the_runtime_keeps_filling_bars_without_volume_data_and_warns_once():
    venue, probe, warnings = _runtime((0, 0, 0))
    assert len(probe.fills) == 1
    assert venue.zero_volume() == {"refused": {}, "volume_unknown": ["A"]}
    assert len(warnings) == 1 and "no bar of A has shown volume" in warnings[0].message
    assert not _runtime(VOLUMES, fill_zero_volume=True)[0].zero_volume()


def test_the_node_summary_reports_the_zero_volume_counts(_registered):
    cfg = {
        "mode": "backtest",
        "account": {"initial_cash": "1000000"},
        "venue": {"type": "sim"},
        "strategies": [{"name": "zero_volume_buyer", "instruments": ["X:A"]}],
    }
    events = [_event(d, v) for d, v in enumerate(VOLUMES)]
    summary = TradingNode(cfg, rules={"*": _rules()}, events=events).run().summary()
    assert summary["zero_volume"] == {"refused": {"A": 2}, "volume_unknown": []}
    cfg["venue"]["fill_zero_volume"] = True
    assert (
        "zero_volume" not in TradingNode(cfg, rules={"*": _rules()}, events=events).run().summary()
    )
