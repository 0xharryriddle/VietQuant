"""TradingNode: config-driven backtest, record/replay, paper with a fake async feed, live guard."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest

from vietquant.adapters.base import AdapterError, OrderRequest, ProviderInfo
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.execution import BpsCommission
from vietquant.backtest.strategy import build_strategy
from vietquant.core.domain import Side
from vietquant.data.bars import MarketData, synthetic_universe
from vietquant.markets.base import FeeSchedule, MarketRules, TickLadder, TradingCalendar
from vietquant.runtime.events import (
    AccountEvent,
    Event,
    FillEvent,
    OrderEvent,
    OrderState,
    PositionEvent,
    QuoteTick,
    TradeTick,
)
from vietquant.runtime.node import TradingNode
from vietquant.runtime.nodeconfig import NodeConfigError
from vietquant.runtime.recorder import MemorySink
from vietquant.runtime.strategy import Strategy, register_strategy

# hosted runners are slower and share their cores between test workers
_TIME_SCALE = float(os.environ.get("VIETQUANT_TEST_TIME_SCALE", "1"))

D = Decimal
START = "2025-01-01T00:00:00+00:00"


def info(name="fake", **kw) -> ProviderInfo:
    base = dict(
        name=name,
        title=name,
        markets=("crypto.spot",),
        data=True,
        streaming=True,
        trading=False,
        paper_trading=False,
        requires_key=False,
        free_tier="",
        terms_url="",
        docs_url="",
    )
    return ProviderInfo(**{**base, **kw})


RULES = MarketRules(
    id="t.node",
    name="t",
    currency="USD",
    calendar=TradingCalendar("always", UTC, ()),
    ticks=TickLadder.flat("0.01"),
    fees=FeeSchedule(commission_bps=D(10)),
    allow_short=False,
)


def quote(i: int, bid="99.9", ask="100.1") -> QuoteTick:
    now = time.time_ns() + i
    return QuoteTick(
        ts_event=now,
        ts_init=now,
        instrument="FAKE:A",
        bid=D(bid),
        bid_size=D(10),
        ask=D(ask),
        ask_size=D(10),
    )


class FakeFeed:
    """Async provider that plays a script, optionally failing at the end."""

    info = info()

    def __init__(self, script: Sequence[Event | float], fail: bool = False) -> None:
        self.script = list(script)
        self.fail = fail
        self.closed = False
        self.subscribed: tuple[Sequence[str], Sequence[str]] | None = None

    async def stream(self, symbols: Sequence[str], channels: Sequence[str]) -> AsyncIterator[Event]:
        self.subscribed = (symbols, channels)
        for item in self.script:
            if isinstance(item, float):
                await asyncio.sleep(item)
            else:
                yield item
        if self.fail:
            raise AdapterError("socket closed")

    async def close(self) -> None:
        self.closed = True

    def bars(self, *a, **k):  # pragma: no cover - protocol completeness
        raise NotImplementedError


class FakeBroker:
    """Async broker: accepts every order, fills market orders at once, reports positions."""

    def __init__(self, *, paper: bool, cash="5000", positions=()) -> None:
        self.info = info("fake-broker", trading=True, paper_trading=paper)
        self.submitted: list[OrderRequest] = []
        self.canceled: list[str] = []
        self.cash = D(cash)
        self._positions = list(positions)
        self._out: asyncio.Queue[Event] = asyncio.Queue()
        self.connected = self.closed = False

    async def connect(self) -> None:
        self.connected = True

    async def submit(self, order: OrderRequest) -> None:
        self.submitted.append(order)
        now = time.time_ns()
        common = dict(
            ts_event=now,
            ts_init=now,
            client_order_id=order.client_order_id,
            instrument=order.instrument,
            side=order.side,
            quantity=order.quantity,
            order_type=order.order_type,
            price=order.price,
        )
        self._out.put_nowait(OrderEvent(state=OrderState.ACCEPTED, venue_order_id="B1", **common))
        if order.order_type == "market":
            self._out.put_nowait(
                FillEvent(
                    ts_event=now,
                    ts_init=now,
                    client_order_id=order.client_order_id,
                    instrument=order.instrument,
                    side=order.side,
                    price=D(100),
                    quantity=order.quantity,
                    trade_id=f"T-{len(self.submitted)}",
                )
            )

    async def cancel(self, client_order_id: str) -> None:
        self.canceled.append(client_order_id)
        now = time.time_ns()
        order = next(o for o in self.submitted if o.client_order_id == client_order_id)
        self._out.put_nowait(
            OrderEvent(
                ts_event=now,
                ts_init=now,
                client_order_id=client_order_id,
                instrument=order.instrument,
                state=OrderState.CANCELED,
                side=order.side,
                quantity=order.quantity,
                order_type=order.order_type,
                price=order.price,
            )
        )

    async def account(self) -> AccountEvent:
        return AccountEvent(
            ts_event=0,
            ts_init=0,
            currency="USD",
            cash=self.cash,
            equity=self.cash,
            buying_power=self.cash,
        )

    async def positions(self) -> list[PositionEvent]:
        return list(self._positions)

    async def events(self) -> AsyncIterator[Event]:
        while True:
            yield await self._out.get()

    async def close(self) -> None:
        self.closed = True


class BuyOnce(Strategy):
    """Buys one unit on the first quote of its instrument (test strategy)."""

    name = "buy_once"

    def __init__(self, strategy_id=None, instruments=(), *, qty="1", kind="market", price=None):
        super().__init__(strategy_id, instruments)
        self.qty, self.kind, self.price = qty, kind, price
        self.sent = False
        self.fills: list[FillEvent] = []

    def on_quote(self, event):
        if not self.sent:
            self.sent = True
            self.submit(event.instrument, "buy", self.qty, self.kind, self.price, "gtc")

    def on_fill(self, event):
        self.fills.append(event)


@pytest.fixture(autouse=True, scope="module")
def _register_test_strategy():
    from vietquant.runtime import strategy as module

    register_strategy("buy_once", BuyOnce)
    yield
    module.STRATEGIES.pop("buy_once", None)


def backtest_config(**overrides):
    config = {
        "mode": "backtest",
        "account": {"currency": "USD", "initial_cash": "100000"},
        "replay": {
            "synthetic": {
                "symbols": ["AAA", "BBB", "CCC"],
                "periods": 150,
                "seed": 21,
                "start": START,
                "interval": "1d",
            }
        },
        "venue": {"type": "sim", "commission_bps": "10", "sell_tax_bps": "5"},
        "strategies": [{"name": "bar:sma_crossover", "params": {"fast": 4, "slow": 15}}],
    }
    config.update(overrides)
    return config


def test_node_backtest_from_config_matches_the_bar_engine_exactly():
    result = TradingNode(backtest_config()).run()
    instruments, bars = synthetic_universe(
        ["AAA", "BBB", "CCC"], start=datetime.fromisoformat(START), periods=150, seed=21
    )
    expected = run_backtest(
        MarketData.from_bars(bars),
        instruments,
        build_strategy("sma_crossover", {"fast": 4, "slow": 15}),
        BacktestConfig(
            initial_cash=D(100000),
            cost=__import__("vietquant.backtest.execution", fromlist=["x"]).CompositeCost(
                BpsCommission(D(10)),
                __import__("vietquant.backtest.execution", fromlist=["x"]).SellTax(D(5)),
            ),
        ),
    )
    assert result.mode == "backtest" and result.events == 450
    assert expected.fills
    assert [(f.instrument[4:], f.side, f.quantity, f.price, f.fee) for f in result.fills] == [
        (f.symbol, f.side, f.quantity, f.price, f.fee) for f in expected.fills
    ]
    assert [e for _, e in result.equity_curve] == list(expected.equity)
    assert result.account.equity == expected.equity[-1]
    summary = result.summary()
    assert summary["fills"] == len(expected.fills) and summary["killed"] is False
    json.dumps(summary)  # JSON-ready


def test_node_backtest_is_deterministic_run_to_run():
    a = TradingNode(backtest_config()).run()
    b = TradingNode(backtest_config()).run()
    assert [f.to_dict() for f in a.fills] == [f.to_dict() for f in b.fills]
    assert a.equity_curve == b.equity_curve


def test_record_then_replay_reproduces_the_backtest(tmp_path):
    rec = tmp_path / "rec"
    original = TradingNode(backtest_config(record={"dir": str(rec)})).run()
    assert list(rec.rglob("bar__*.jsonl"))
    replay_cfg = backtest_config(
        replay={"files": [str(rec)]},
        strategies=[
            {
                "name": "bar:sma_crossover",
                "params": {"fast": 4, "slow": 15},
                "instruments": ["SIM:AAA", "SIM:BBB", "SIM:CCC"],
            }
        ],
    )
    for key in ("commission_bps", "sell_tax_bps"):  # fees now come from the explicit rules
        del replay_cfg["venue"][key]
    replay_cfg["venue"]["max_leverage"] = "1"  # the synthetic default, stated explicitly here
    from vietquant.runtime.rules import rules_from_instrument

    instruments, _ = synthetic_universe(
        ["AAA", "BBB", "CCC"], start=datetime.fromisoformat(START), periods=150, seed=21
    )
    rules = {
        f"SIM:{s}": rules_from_instrument(
            "SIM", i, currency="USD", commission_bps=D(10), sell_tax_bps=D(5)
        )
        for s, i in instruments.items()
    }
    replayed = TradingNode(replay_cfg, rules=rules).run()
    assert [f.to_dict() for f in replayed.fills] == [f.to_dict() for f in original.fills]
    assert replayed.account.equity == original.account.equity


def test_venue_fees_are_rejected_when_a_market_profile_sets_them():
    config = backtest_config()
    config["market"] = "us.equity"
    with pytest.raises(NodeConfigError, match="venue.commission_bps, venue.sell_tax_bps"):
        TradingNode(config)


def test_record_to_the_lake_and_replay_from_it(tmp_path):
    pytest.importorskip("pyarrow")
    pytest.importorskip("duckdb")
    from vietquant.lake import Lake
    from vietquant.runtime.rules import rules_from_instrument

    root = tmp_path / "lake"
    original = TradingNode(
        backtest_config(record={"lake": str(root), "kinds": ["bar", "fill"]})
    ).run()
    lake = Lake(root)
    stored = list(lake.events())
    assert sum(e.kind == "bar" for e in stored) == 150 * 3
    # Parquet stores exact decimals but not trailing zeros (75.00 -> 75), and orders ties by
    # canonical row order: compare by value, by order id.
    by_id = lambda events: sorted(events, key=lambda e: e.client_order_id)  # noqa: E731
    assert by_id(e for e in stored if e.kind == "fill") == by_id(original.fills)
    instruments, _ = synthetic_universe(
        ["AAA", "BBB", "CCC"], start=datetime.fromisoformat(START), periods=150, seed=21
    )
    rules = {
        f"SIM:{s}": rules_from_instrument(
            "SIM", i, currency="USD", commission_bps=D(10), sell_tax_bps=D(5)
        )
        for s, i in instruments.items()
    }
    cfg = backtest_config(
        strategies=[
            {
                "name": "bar:sma_crossover",
                "params": {"fast": 4, "slow": 15},
                "instruments": ["SIM:AAA", "SIM:BBB", "SIM:CCC"],
            }
        ],
        venue={"type": "sim", "max_leverage": "1"},
    )
    del cfg["replay"]
    replayed = TradingNode(cfg, rules=rules, events=lake.events(kinds=["bar"])).run()
    assert replayed.fills == original.fills
    assert replayed.account.equity == original.account.equity


def test_record_lake_needs_pyarrow_and_exactly_one_target(tmp_path, monkeypatch):
    both = backtest_config(record={"dir": str(tmp_path / "a"), "lake": str(tmp_path / "b")})
    with pytest.raises(NodeConfigError, match="exactly one of 'dir'"):
        TradingNode(both)
    with pytest.raises(NodeConfigError, match="exactly one of 'dir'"):
        TradingNode(backtest_config(record={"kinds": ["bar"]}))
    with pytest.raises(NodeConfigError, match=r"record\.gzip"):
        TradingNode(backtest_config(record={"lake": str(tmp_path / "b"), "gzip": True}))
    monkeypatch.setitem(sys.modules, "pyarrow", None)  # import raises ModuleNotFoundError
    with pytest.raises(NodeConfigError, match=r"vietquant\[data\]"):
        TradingNode(backtest_config(record={"lake": str(tmp_path / "b")}))


def test_replay_window_and_event_limit():
    full = TradingNode(backtest_config()).run()
    cfg = backtest_config()
    cfg["replay"]["end"] = "2025-02-01T00:00:00+00:00"
    cut = TradingNode(cfg).run()
    assert cut.events == 32 * 3 < full.events  # Jan 1 .. Feb 1 inclusive
    cfg = backtest_config(run={"max_events": 60})
    assert TradingNode(cfg).run().events == 60


def test_injected_events_and_extra_sinks():
    sink = MemorySink()
    trades = [
        TradeTick(ts_event=t, ts_init=t, instrument="FAKE:A", price=D(100 + t), size=D(1))
        for t in range(1, 6)
    ]
    quotes = [
        QuoteTick(
            ts_event=0,
            ts_init=0,
            instrument="FAKE:A",
            bid=D("99.9"),
            bid_size=D(10),
            ask=D("100.1"),
            ask_size=D(10),
        )
    ]
    cfg = {
        "mode": "backtest",
        "strategies": [
            {"name": "buy_once", "params": {"qty": "2"}, "instruments": ["FAKE:A"]},
        ],
    }
    node = TradingNode(cfg, rules={"*": RULES}, events=[*quotes, *trades], sinks=[sink])
    result = node.run()
    assert result.events == 6 and len(sink.events) == 6
    assert [f.price for f in result.fills] == [D("100.1")]  # market buy filled at the ask


@pytest.mark.parametrize(
    ("patch", "message"),
    [
        ({"mode": "banana"}, "mode must be"),
        ({"bogus": 1}, "unknown keys"),
        ({"strategies": [{"name": "nope"}]}, "unknown strategy"),
        ({"strategies": [{"name": "bar:sma_crossover", "params": {"fast": 9, "slow": 3}}]}, "fast"),
        (
            {"strategies": [{"name": "bar:sma_crossover", "params": {"bogus": 1}}]},
            "invalid parameters",
        ),
        ({"risk": {"max_order_notional": "x"}}, "risk.max_order_notional"),
        ({"venue": {"type": "broker", "provider": "p"}}, "backtest cannot use"),
        ({"venue": {"latency_ns": -1}}, "latency_ns"),
        ({"venue": {"queue": "middle"}}, "queue"),
        ({"account": {"initial_cash": 1.5}}, "account.initial_cash"),
        ({"replay": {}}, "replay needs"),
        ({"replay": {"synthetic": {"symbols": ["A"]}}}, "missing keys"),
        ({"replay": {"files": ["/definitely/missing.jsonl"]}}, "does not exist"),
        ({"replay": {"start": "yesterday", "files": []}}, "ISO-8601"),
        ({"market": "mars.exchange"}, "unknown market"),
        ({"record": {"dir": "x", "kinds": ["tradez"]}}, "record.kinds"),
    ],
)
def test_config_errors_name_the_field(patch, message):
    config = backtest_config()
    config.update(patch)
    with pytest.raises(NodeConfigError, match=message):
        TradingNode(config)


def test_backtest_requires_replay_and_run_requires_backtest_mode():
    cfg = backtest_config()
    del cfg["replay"]
    with pytest.raises(NodeConfigError, match="needs a 'replay'"):
        TradingNode(cfg)
    paper = TradingNode({"mode": "paper", "feeds": [{"provider": "fake", "symbols": ["A"]}]})
    with pytest.raises(NodeConfigError, match="run_live"):
        paper.run()
    with pytest.raises(NodeConfigError, match="uses run"):
        asyncio.run(TradingNode(backtest_config()).run_live())


# -- paper ---------------------------------------------------------------------------------


def paper_config(**overrides):
    config = {
        "mode": "paper",
        "account": {"currency": "USD", "initial_cash": "100000"},
        "feeds": [{"provider": "fake", "symbols": ["A"], "channels": ["quotes"]}],
        "strategies": [
            {"name": "buy_once", "params": {"qty": "3"}, "instruments": ["FAKE:A"], "id": "buyer"}
        ],
        "run": {"duration_s": 5},
    }
    config.update(overrides)
    return config


def test_paper_mode_trades_a_live_feed_against_the_paper_venue():
    feed = FakeFeed([quote(0), 0.01, quote(1), 0.01, quote(2)])
    node = TradingNode(paper_config(), rules={"*": RULES}, provider_factory=lambda name, **o: feed)
    result = asyncio.run(node.run_live(install_signal_handlers=False))
    assert feed.subscribed == (["A"], ["quotes"]) and feed.closed
    assert [(f.price, f.quantity, f.liquidity) for f in result.fills] == [
        (D("100.1"), D(3), "taker")
    ]
    assert result.fills[0].fee == D("100.1") * 3 * D(10) / 10_000
    assert result.positions[0].quantity == D(3)
    assert result.account.cash == D(100000) - D("100.1") * 3 - result.fills[0].fee
    assert result.summary()["order_states"] == {"filled": 1}
    assert not result.killed


def test_paper_mode_market_maker_quotes_then_cancels_everything_on_shutdown():
    feed = FakeFeed([quote(0), 0.1, quote(1, "99.5", "100.5"), 0.1, quote(2, "99.0", "100.0"), 0.1])
    cfg = paper_config(
        strategies=[
            {
                "name": "market_maker",
                "params": {
                    "instrument": "FAKE:A",
                    "half_spread_bps": "20",
                    "quote_size": "2",
                    "max_position": "10",
                    "refresh_s": 0.02,
                },
            }
        ]
    )
    node = TradingNode(cfg, rules={"*": RULES}, provider_factory=lambda name, **o: feed)
    result = asyncio.run(node.run_live(install_signal_handlers=False))
    mm = node.runtime.strategies[0]
    assert mm.quotes_sent >= 1
    final = {}
    for event in result.orders:
        final[event.client_order_id] = event.state
    assert OrderState.CANCELED in final.values()
    assert all(state.is_terminal for state in final.values())  # nothing left working
    assert node.runtime.oms.open_orders() == []
    bids = [o for o in result.orders if o.state is OrderState.ACCEPTED and o.side is Side.BUY]
    assert bids and all(o.price % D("0.01") == 0 for o in bids)  # snapped to the tick ladder


def test_strategy_timers_stop_at_shutdown():
    """A live clock fires on the event loop whether or not the node still runs: after shutdown a
    market maker must not requote (it used to, leaving a working order behind)."""

    async def session():
        feed = FakeFeed([quote(0), 0.1])
        cfg = paper_config(
            strategies=[
                {
                    "name": "market_maker",
                    "params": {"instrument": "FAKE:A", "quote_size": "2", "refresh_s": 0.02},
                }
            ]
        )
        node = TradingNode(cfg, rules={"*": RULES}, provider_factory=lambda name, **o: feed)
        result = await node.run_live(install_signal_handlers=False)
        mm = node.runtime.strategies[0]
        at_return = (mm.quotes_sent, len(result.orders))
        await asyncio.sleep(0.1)  # five refresh periods on the same loop
        return node, mm, result, at_return

    node, mm, result, at_return = asyncio.run(session())
    assert at_return[0] >= 1
    assert (mm.quotes_sent, len(result.orders)) == at_return
    assert node.runtime.oms.open_orders() == []
    assert node.runtime.clock.timer_names == ()  # the armed timer was cancelled when it fired


def test_feed_failure_trips_the_kill_switch_and_shuts_down_cleanly():
    feed = FakeFeed([quote(0), 0.01], fail=True)
    cfg = paper_config(
        strategies=[
            {
                "name": "buy_once",
                "params": {"qty": "1", "kind": "limit", "price": "50"},
                "instruments": ["FAKE:A"],
            }
        ]
    )
    node = TradingNode(cfg, rules={"*": RULES}, provider_factory=lambda name, **o: feed)
    result = asyncio.run(node.run_live(install_signal_handlers=False))
    assert result.killed and "feed fake failed" in result.kill_reason
    assert any("socket closed" in log.message for log in result.logs)
    assert result.summary()["order_states"] == {"canceled": 1}  # resting limit pulled on kill
    assert feed.closed


def test_duration_and_request_stop_end_a_quiet_session():
    class Quiet(FakeFeed):
        async def stream(self, symbols, channels):
            yield quote(0)
            await asyncio.sleep(30)  # the feed never ends by itself

    node = TradingNode(
        paper_config(run={"duration_s": 0.05}),
        rules={"*": RULES},
        provider_factory=lambda name, **o: Quiet([]),
    )
    started = time.monotonic()
    result = asyncio.run(node.run_live(install_signal_handlers=False))
    assert time.monotonic() - started < 3 * _TIME_SCALE and result.events == 1

    async def stopper() -> int:
        node2 = TradingNode(
            paper_config(run={}), rules={"*": RULES}, provider_factory=lambda n, **o: Quiet([])
        )
        asyncio.get_running_loop().call_later(0.05, node2.request_stop)
        return (await node2.run_live(install_signal_handlers=False)).events

    assert asyncio.run(stopper()) == 1

    async def stopped_before_it_started() -> float:
        node3 = TradingNode(
            paper_config(run={}), rules={"*": RULES}, provider_factory=lambda n, **o: Quiet([])
        )
        node3.request_stop()  # e.g. a bot told to stop while the session is still connecting
        began = time.monotonic()
        await node3.run_live(install_signal_handlers=False)
        return time.monotonic() - began

    assert asyncio.run(stopped_before_it_started()) < 3 * _TIME_SCALE


def test_feed_section_is_validated():
    for feeds, message in (
        ([], "non-empty 'feeds'"),
        ([{"provider": "x"}], "missing keys"),
        ([{"provider": "x", "symbols": ["A"], "channels": ["ticks"]}], "unknown"),
        ([{"provider": "x", "symbols": []}], "symbols"),
    ):
        node = TradingNode(paper_config(feeds=feeds), rules={"*": RULES})
        with pytest.raises(NodeConfigError, match=message):
            asyncio.run(node.run_live(install_signal_handlers=False))


# -- broker venue and the live guard ------------------------------------------------------------


def broker_config(mode, **overrides):
    config = paper_config(
        mode=mode, venue={"type": "broker", "provider": "fake-broker", "options": {"k": "v"}}
    )
    config.update(overrides)
    return config


def factory_for(feed, broker):
    def make(name, **options):
        return broker if name == "fake-broker" else feed

    return make


def test_broker_venue_forwards_orders_routes_events_and_seeds_the_ledger():
    broker = FakeBroker(
        paper=True,
        cash="5000",
        positions=[
            PositionEvent(
                ts_event=0,
                ts_init=0,
                instrument="FAKE:A",
                quantity=D(4),
                average_price=D(90),
                settled=D(4),
            )
        ],
    )
    feed = FakeFeed([quote(0), 0.05, quote(1), 0.05])
    node = TradingNode(
        broker_config("paper"), rules={"*": RULES}, provider_factory=factory_for(feed, broker)
    )
    result = asyncio.run(node.run_live(install_signal_handlers=False))
    assert broker.connected and broker.closed
    (request,) = broker.submitted
    assert (request.instrument, request.side, request.quantity) == ("FAKE:A", Side.BUY, D(3))
    assert request.client_order_id.startswith("VQ")
    assert [f.price for f in result.fills] == [D(100)]
    assert result.positions[0].quantity == D(7)  # seeded 4 + bought 3
    assert result.positions[0].average_price == (D(4) * 90 + D(3) * 100) / 7
    assert result.summary()["order_states"] == {"filled": 1}
    assert any("ledger seeded from broker" in log.message for log in result.logs)


@pytest.mark.parametrize("terminal", [OrderState.CANCELED, OrderState.EXPIRED])
def test_a_fill_that_arrives_after_the_cancel_report_still_reaches_the_ledger(terminal):
    class LateFill(FakeBroker):
        """Accepts the order, reports it ``terminal`` with 2 of 3 filled, then sends the fill."""

        async def submit(self, order):
            self.submitted.append(order)
            now = time.time_ns()
            common = dict(
                ts_event=now,
                ts_init=now,
                client_order_id=order.client_order_id,
                instrument=order.instrument,
                side=order.side,
                quantity=order.quantity,
                order_type=order.order_type,
                price=order.price,
            )
            self._out.put_nowait(
                OrderEvent(state=OrderState.ACCEPTED, venue_order_id="B1", **common)
            )
            self._out.put_nowait(OrderEvent(state=terminal, filled=D(2), **common))
            self._out.put_nowait(
                FillEvent(
                    ts_event=now,
                    ts_init=now,
                    client_order_id=order.client_order_id,
                    instrument=order.instrument,
                    side=order.side,
                    price=D(95),
                    quantity=D(2),
                    fee=D("0.5"),
                    trade_id="LATE-1",
                )
            )

    broker = LateFill(paper=True, cash="5000")
    feed = FakeFeed([quote(0), 0.2])
    cfg = broker_config(
        "paper",
        strategies=[
            {
                "name": "buy_once",
                "params": {"qty": "3", "kind": "limit", "price": "95"},
                "instruments": ["FAKE:A"],
                "id": "buyer",
            }
        ],
    )
    node = TradingNode(cfg, rules={"*": RULES}, provider_factory=factory_for(feed, broker))
    result = asyncio.run(node.run_live(install_signal_handlers=False))
    assert [(f.quantity, f.price) for f in result.fills] == [(D(2), D(95))]
    (position,) = result.positions
    assert (position.quantity, position.average_price) == (D(2), D(95))
    assert result.account.cash == D(5000) - D(2) * 95 - D("0.5")
    assert result.orders[-1].state is terminal  # the late fill did not reopen the order
    assert result.summary()["order_states"] == {terminal.value: 1}
    assert not result.killed


def test_broker_submit_failure_becomes_a_rejected_order():
    class Broken(FakeBroker):
        async def submit(self, order):
            raise AdapterError("order rejected: bad tick")

    broker = Broken(paper=True)
    feed = FakeFeed([quote(0), 0.05])
    node = TradingNode(
        broker_config("paper"), rules={"*": RULES}, provider_factory=factory_for(feed, broker)
    )
    result = asyncio.run(node.run_live(install_signal_handlers=False))
    rejected = [o for o in result.orders if o.state is OrderState.REJECTED]
    assert rejected and "order rejected: bad tick" in rejected[0].reason
    assert not result.fills


def test_paper_mode_refuses_a_broker_that_sends_real_orders():
    broker = FakeBroker(paper=False)
    node = TradingNode(
        broker_config("paper"),
        rules={"*": RULES},
        provider_factory=factory_for(FakeFeed([]), broker),
    )
    with pytest.raises(NodeConfigError, match="sends real orders"):
        asyncio.run(node.run_live(install_signal_handlers=False))


def test_live_mode_needs_the_config_acknowledgement_and_the_cli_flag():
    cfg = broker_config("live")
    with pytest.raises(NodeConfigError, match="i_understand_this_sends_real_orders"):
        TradingNode(cfg, allow_live=True)
    cfg["i_understand_this_sends_real_orders"] = False
    with pytest.raises(NodeConfigError, match="i_understand_this_sends_real_orders"):
        TradingNode(cfg, allow_live=True)
    cfg["i_understand_this_sends_real_orders"] = True
    with pytest.raises(NodeConfigError, match="--live"):
        TradingNode(cfg)
    live = broker_config("live", i_understand_this_sends_real_orders=True)
    live["venue"] = {"type": "paper"}
    with pytest.raises(NodeConfigError, match="needs venue.type 'broker'"):
        TradingNode(live, allow_live=True)
    # the acknowledgement in a non-live config is itself an error (it would be silently ignored)
    stray = paper_config(i_understand_this_sends_real_orders=True)
    with pytest.raises(NodeConfigError, match="mode is 'paper'"):
        TradingNode(stray)


def test_live_mode_runs_through_the_broker_when_both_guards_are_given(monkeypatch, tmp_path):
    monkeypatch.setenv("VIETQUANT_ALLOW_MAINNET", "1")
    broker = FakeBroker(paper=False)
    feed = FakeFeed([quote(0), 0.05])
    node = TradingNode(
        broker_config(
            "live",
            i_understand_this_sends_real_orders=True,
            risk={
                "max_position_by_instrument": {"FAKE:A": "10"},
                "max_order_notional": "10000",
                "max_gross_exposure": "50000",
                "daily_loss_limit": "500",
            },
            killswitch={"stale_data_ms": 5000},
        ),
        base_dir=tmp_path,
        allow_live=True,
        rules={"*": RULES},
        provider_factory=factory_for(feed, broker),
    )
    result = asyncio.run(node.run_live(install_signal_handlers=False))
    assert result.mode == "live" and len(broker.submitted) == 1 and len(result.fills) == 1
    assert any("Live trading is not recommended" in event.message for event in result.logs)


# -- CLI -------------------------------------------------------------------------------------


def cli(argv):
    from vietquant.cli.live import add_feed_parser, add_live_parser, run_live

    parser = argparse.ArgumentParser(prog="vietquant")
    commands = parser.add_subparsers(dest="command", required=True)
    add_live_parser(commands)
    add_feed_parser(commands)
    return run_live(parser.parse_args(argv))


def test_cli_live_replay_and_run_backtest(tmp_path, capsys):
    path = tmp_path / "bt.json"
    path.write_text(json.dumps(backtest_config()))
    assert cli(["live", "replay", str(path), "--json"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["mode"] == "backtest" and summary["fills"] > 0
    assert cli(["live", "run", str(path)]) == 0
    assert "equity:" in capsys.readouterr().out


def test_cli_live_kill_mode_addresses_the_files_of_a_node_started_with_that_mode(tmp_path, capsys):
    from vietquant.runtime.killswitch import KillState, read_state, write_state

    config = broker_config("testnet")
    del config["mode"]  # the node is started with `live run --mode testnet`
    path = tmp_path / "node.json"
    path.write_text(json.dumps(config))
    node = TradingNode(config, base_dir=tmp_path, mode="testnet")
    state_file, trigger_file = node._state_path, node._trigger_path
    assert state_file is not None and trigger_file is not None

    assert cli(["live", "kill", str(path)]) == 2  # without --mode the config means paper
    assert "--mode" in capsys.readouterr().err
    assert not trigger_file.exists()
    assert cli(["live", "kill", str(path), "--mode", "testnet", "--reason", "stop"]) == 0
    assert trigger_file.exists()

    write_state(state_file, KillState(True, "manual", "operator", 1, {"mode": "testnet"}))
    assert cli(["live", "kill", str(path), "--status", "--mode", "testnet"]) == 3
    assert "operator" in capsys.readouterr().out
    assert cli(["live", "kill", str(path), "--reset"]) == 0  # the paper paths: nothing there
    assert state_file.exists() and trigger_file.exists()
    capsys.readouterr()
    assert cli(["live", "kill", str(path), "--reset", "--mode", "testnet"]) == 0
    assert not trigger_file.exists()
    state = read_state(state_file)
    assert state is not None and not state.armed


def test_cli_errors_exit_2_with_a_vietquant_error_line(tmp_path, capsys):
    live = tmp_path / "live.json"
    live.write_text(json.dumps(broker_config("live")))
    assert cli(["live", "run", str(live), "--live"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("vietquant: error:") and "i_understand_this_sends_real_orders" in err
    assert cli(["live", "run", str(tmp_path / "nope.json")]) == 2
    assert "cannot read" in capsys.readouterr().err
    bad = tmp_path / "bad.json"
    bad.write_text("[1, 2")
    assert cli(["live", "run", str(bad)]) == 2
    assert "not valid JSON" in capsys.readouterr().err
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps(backtest_config()))
    assert cli(["live", "run", str(cfg), "--mode", "live", "--live"]) == 2
    assert cli(["feed", "tail", "no-such-provider", "--symbols", "A"]) == 2
    assert "unknown provider" in capsys.readouterr().err
    assert (
        cli(
            [
                "feed",
                "record",
                "binance",
                "--symbols",
                "A",
                "--out",
                str(tmp_path),
                "--option",
                "oops",
            ]
        )
        == 2
    )


def test_cli_feed_record_and_tail_use_the_provider_registry(tmp_path, capsys):
    from vietquant.adapters import _CUSTOM, register_provider

    class Tape:
        info = info("tape-test")

        def __init__(self, **options):
            self.options = options

        async def stream(self, symbols, channels):
            for i in range(3):
                yield TradeTick(
                    ts_event=1_700_000_000_000_000_000 + i,
                    ts_init=1_700_000_000_000_000_000 + i,
                    instrument=f"TAPE:{symbols[0]}",
                    price=D(10 + i),
                    size=D(1),
                )

        async def close(self):
            return None

    register_provider("tape-test", Tape)
    try:
        out = tmp_path / "tape"
        assert (
            cli(
                [
                    "feed",
                    "record",
                    "tape-test",
                    "--symbols",
                    "X",
                    "--channels",
                    "trades",
                    "--out",
                    str(out),
                    "--duration",
                    "2",
                    "--option",
                    "k=v",
                ]
            )
            == 0
        )
        assert "recorded 3 events" in capsys.readouterr().out
        from vietquant.runtime.replay import read_jsonl

        assert [e.price for e in read_jsonl(out)] == [D(10), D(11), D(12)]
        assert cli(["feed", "tail", "tape-test", "--symbols", "X", "--limit", "2"]) == 0
        lines = capsys.readouterr().out.strip().splitlines()
        assert [json.loads(line)["price"] for line in lines] == ["10", "11"]
    finally:
        _CUSTOM.pop("tape-test", None)


def test_example_configs_are_valid(tmp_path):
    examples = sorted(Path(__file__).resolve().parents[1].glob("examples/live/*.json"))
    assert examples, "examples/live must ship configs"
    for path in examples:
        config = json.loads(path.read_text())
        mode = config.get("mode")
        if "record" in config:
            config["record"]["dir"] = str(tmp_path / path.stem)  # never write into the repo
        node = TradingNode(config, base_dir=path.parent, allow_live=True, rules=_rules_for(config))
        assert node.mode == mode
        if mode == "backtest":
            result = node.run()
            assert result.events > 0 and not result.killed, path.name


def _rules_for(config):
    return {"*": RULES} if "replay" not in config else None


# -- robustness ----------------------------------------------------------------------------------


def test_sigint_shuts_a_live_session_down_gracefully():
    import os
    import signal

    class Quiet(FakeFeed):
        async def stream(self, symbols, channels):
            yield quote(0)
            await asyncio.sleep(30)

    node = TradingNode(
        paper_config(run={}),
        rules={"*": RULES},
        provider_factory=lambda name, **o: Quiet([]),
    )

    async def scenario():
        asyncio.get_running_loop().call_later(0.05, os.kill, os.getpid(), signal.SIGINT)
        return await node.run_live()  # installs the SIGINT handler itself

    started = time.monotonic()
    result = asyncio.run(scenario())
    assert time.monotonic() - started < 5 * _TIME_SCALE and result.events == 1 and not result.killed
    assert node.runtime.oms.open_orders() == []


def test_venue_exceptions_reject_the_order_instead_of_losing_it():
    from vietquant.runtime.kernel import Runtime
    from vietquant.runtime.venues.sim import SimulatedVenue

    class Exploding(SimulatedVenue):
        def submit(self, request):
            raise ConnectionError("gateway down")

    rt = Runtime(rules=lambda _i: RULES, venue=Exploding(lambda _i: RULES), initial_cash=D(1000))
    probe = BuyOnce("p", ["FAKE:A"])
    rt.add_strategy(probe)
    rt.start(0)
    cid = rt.submit_order("p", "FAKE:A", Side.BUY, D(1), "market", None, "day")
    order = rt.oms.get(cid)
    assert order.state is OrderState.REJECTED and "ConnectionError: gateway down" in order.reason


def test_venue_reports_for_unknown_orders_raise_in_backtests_and_are_logged_live():
    from vietquant.runtime.kernel import Runtime
    from vietquant.runtime.oms import UnknownOrder
    from vietquant.runtime.venues.sim import SimulatedVenue

    stray = FillEvent(
        ts_event=1,
        ts_init=1,
        client_order_id="NOT-OURS",
        instrument="FAKE:A",
        side=Side.BUY,
        price=D(1),
        quantity=D(1),
    )
    strict = Runtime(rules=lambda _i: RULES, venue=SimulatedVenue(lambda _i: RULES))
    with pytest.raises(UnknownOrder):
        strict._on_venue_event(stray)
    lenient = Runtime(rules=lambda _i: RULES, venue=SimulatedVenue(lambda _i: RULES), strict=False)
    logs = []
    from vietquant.runtime.events import LogEvent

    lenient.bus.subscribe(LogEvent, logs.append)
    lenient._on_venue_event(stray)
    assert "NOT-OURS" in logs[0].message and lenient.accounting.quantity("FAKE:A") == 0


def test_shutdown_cancels_resting_orders_at_the_broker():
    broker = FakeBroker(paper=True)
    feed = FakeFeed([quote(0), 0.05])
    cfg = broker_config(
        "paper",
        strategies=[
            {
                "name": "buy_once",
                "params": {"qty": "1", "kind": "limit", "price": "50"},
                "instruments": ["FAKE:A"],
            }
        ],
    )
    node = TradingNode(cfg, rules={"*": RULES}, provider_factory=factory_for(feed, broker))
    result = asyncio.run(node.run_live(install_signal_handlers=False))
    (request,) = broker.submitted
    assert broker.canceled == [request.client_order_id]
    assert result.summary()["order_states"] == {"canceled": 1}
    assert node.runtime.oms.open_orders() == [] and broker.closed


def test_named_markets_build_rulebooks_resolved_by_the_clock_date():
    from vietquant.core.domain import to_ns
    from vietquant.markets import get_market
    from vietquant.markets.rulebook import Rulebook

    config = backtest_config(
        markets={"SIM": "vn.hose"}, account={"currency": "VND", "initial_cash": "1000000"}
    )
    config.pop("venue", None)
    rt = TradingNode(config).runtime
    source = rt.rules_of("SIM:AAA")
    assert isinstance(source, Rulebook) and source.latest.rules is get_market("vn.hose")
    assert rt.rules("SIM:AAA") is source.latest.rules  # clock not started: latest
    for day, settlement in ((26, 3), (29, 2)):  # sellable T+3 until 2022-08-29, T+2 from it
        rt.clock.advance_to(to_ns(datetime(2022, 8, day, 3, tzinfo=UTC)))
        assert rt.rules("SIM:AAA").settlement_days == settlement
