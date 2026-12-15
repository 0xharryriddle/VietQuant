"""Runtime-only executors: TWAP wrapper, cross-instrument arbitrage and XEMM."""

from __future__ import annotations

from decimal import Decimal

import pytest

from vietquant import markets
from vietquant.backtest.executors import CloseType, CreateExecutor, ExecFill, Side, executor_report
from vietquant.core.domain import Instrument
from vietquant.runtime.events import QuoteTick
from vietquant.runtime.executors import (
    ArbitrageConfig,
    ArbitrageExecutor,
    RuntimeExecutorStrategy,
    TwapConfig,
    TwapExecutorWrapper,
    XemmConfig,
    XemmExecutor,
)
from vietquant.runtime.kernel import Runtime
from vietquant.runtime.rules import rules_from_instrument
from vietquant.runtime.venues.sim import SimulatedVenue

D = Decimal
S = 10**9
INST = Instrument("X", tick_size=D("0.01"))


def quote(ts, instrument, bid, ask, size=1000):
    return QuoteTick(
        ts_event=ts, ts_init=ts, instrument=instrument,
        bid=D(bid), bid_size=D(size), ask=D(ask), ask_size=D(size),
    )  # fmt: skip


def session(instruments, controller, events, bps=10):
    rules = {
        i: rules_from_instrument(i.split(":")[0], INST, currency="USD", commission_bps=D(bps))
        for i in instruments
    }
    venue = SimulatedVenue(rules.__getitem__, max_leverage=D(1))
    rt = Runtime(rules=rules, venue=venue, initial_cash=D(10**6), currency="USD")
    strategy = RuntimeExecutorStrategy(instruments=instruments, controllers=controller)
    rt.add_strategy(strategy)
    rt.run(iter(events))
    return rt, strategy


def create_once(factory):
    def controller(view):
        return [] if view.executors else [CreateExecutor(factory())]

    return controller


# ------------------------------------------------------------------------------ TWAP


def test_twap_wrapper_reports_slices_average_price_and_cost_against_arrival():
    events = [
        quote(S + i * S // 2, "V1:X", f"{99.9 + i * 0.1:.1f}", f"{100 + i * 0.1:.1f}")
        for i in range(14)
    ]
    rt, strategy = session(
        ["V1:X"],
        create_once(
            lambda: TwapExecutorWrapper(TwapConfig("V1:X", "buy", D(100), duration_s=4, slices=4))
        ),
        events,
    )
    ex = strategy.orchestrator.get("twap-1")
    fills = rt.cache.fills()
    assert [(f.quantity, f.price) for f in fills] == [
        (D(25), D("100.0")), (D(25), D("100.1")), (D(25), D("100.3")), (D(25), D("100.5")),
    ]  # fmt: skip
    assert ex.close_type is CloseType.COMPLETED and ex.held == D(100)
    assert ex.avg_entry == D("100.225")  # (100.0 + 100.1 + 100.3 + 100.5) / 4
    assert ex.arrival == D("99.95")  # the mid when it started
    assert ex.net_pnl == (ex.arrival - ex.avg_entry) * 100 - ex.fees
    assert executor_report(strategy.orchestrator)["kind"] == ("twap",)


def test_twap_wrapper_rejects_a_short_sale_on_hose_without_inventory():
    hose = markets.get_market("vn.hose")
    rules = {"HOSE:AAA": hose}
    rt = Runtime(
        rules=rules,
        venue=SimulatedVenue(rules.__getitem__, max_leverage=D(1)),
        initial_cash=D(10**9),
        currency="VND",
    )
    strategy = RuntimeExecutorStrategy(
        instruments=["HOSE:AAA"],
        controllers=create_once(
            lambda: TwapExecutorWrapper(TwapConfig("HOSE:AAA", "sell", D(100)))
        ),
    )
    rt.add_strategy(strategy)
    rt.run(iter([quote(S, "HOSE:AAA", 25_000, 25_050)]))
    ex = strategy.orchestrator.get("twap-1")
    assert ex.close_type is CloseType.FAILED and ex.reason == "short selling not allowed on vn.hose"


# --------------------------------------------------------------------------- arbitrage


def arb(min_profitability="0.002"):
    return create_once(
        lambda: ArbitrageExecutor(
            ArbitrageConfig("V1:X", "V2:X", D(100), min_profitability=D(min_profitability))
        )
    )


def test_arbitrage_trades_once_the_net_edge_clears_the_threshold():
    events = [
        quote(1, "V1:X", "99.9", "100.0"), quote(1, "V2:X", "100.1", "100.2"),  # no edge
        quote(2, "V1:X", "99.9", "100.0"), quote(2, "V2:X", "100.5", "100.6"),  # edge
        quote(3, "V1:X", "99.9", "100.0"), quote(3, "V2:X", "100.5", "100.6"),
    ]  # fmt: skip
    rt, strategy = session(["V1:X", "V2:X"], arb(), events)
    ex = strategy.orchestrator.get("arbitrage-1")
    # edge = (100.5 (1 - 0.001) - 100 (1 + 0.001)) / (100 (1 + 0.001))
    edge = (D("100.5") * D("0.999") - D(100) * D("1.001")) / (D(100) * D("1.001"))
    assert ex.edge == edge
    assert [(f.instrument, f.side, f.price) for f in rt.cache.fills()] == [
        ("V1:X", Side.BUY, D("100.0")), ("V2:X", Side.SELL, D("100.5")),
    ]  # fmt: skip
    assert ex.close_type is CloseType.COMPLETED
    assert ex.realized == D(50) and ex.fees == D("10.0") + D("10.05")
    assert ex.net_pnl == rt.accounting.cash - D(10**6)  # both legs are flat in cash terms


def test_arbitrage_stays_idle_below_the_threshold():
    events = [quote(i, "V1:X", "99.9", "100.0") for i in range(1, 4)]
    events = [
        e
        for i in range(1, 4)
        for e in (quote(i, "V1:X", "99.9", "100.0"), quote(i, "V2:X", "100.3", "100.4"))
    ]
    rt, strategy = session(["V1:X", "V2:X"], arb("0.002"), events)
    assert not rt.cache.fills()
    assert strategy.orchestrator.get("arbitrage-1").is_active


def test_arbitrage_sizes_to_the_quoted_depth():
    events = [
        quote(1, "V1:X", "99.9", "100.0", size=60), quote(1, "V2:X", "100.5", "100.6", size=80),
        quote(2, "V1:X", "99.9", "100.0", size=60), quote(2, "V2:X", "100.5", "100.6", size=80),
    ]  # fmt: skip
    rt, _ = session(["V1:X", "V2:X"], arb(), events)
    assert {f.quantity for f in rt.cache.fills()} == {D(60)}


class FakePort:
    """Just enough of the executor port to drive a state machine by hand."""

    ts_ns = 0
    last_error = ""

    def __init__(self, quotes, rules, positions=None):
        self.quotes, self._rules, self.positions = quotes, rules, positions or {}
        self.sent, self.cancelled = [], []
        self.open = set()

    def quote(self, symbol):
        return self.quotes[symbol]

    def rules(self, symbol):
        return self._rules[symbol]

    def price(self, symbol):
        return self.quotes[symbol].bid

    def is_fresh(self, symbol):
        return False

    def position(self, symbol):
        return self.positions.get(symbol, D(0))

    def multiplier(self, symbol):
        return D(1)

    def round_price(self, symbol, price, side):
        return self._rules[symbol].ticks.round(price, side)

    def round_quantity(self, symbol, quantity):
        return (quantity // 1) * 1

    def submit(self, symbol, side, quantity, kind, **kw):
        handle = f"h{len(self.sent) + 1}"
        self.sent.append(
            {"handle": handle, "symbol": symbol, "side": side, "qty": quantity, "kind": kind, **kw}
        )
        self.open.add(handle)
        return handle

    def cancel(self, handle):
        self.cancelled.append(handle)
        self.open.discard(handle)

    def is_open(self, handle):
        return handle in self.open


def fake_rules(bps=10):
    return {
        s: rules_from_instrument(s[:2], INST, currency="USD", commission_bps=D(bps))
        for s in ("V1:X", "V2:X")
    }


def test_arbitrage_hedges_the_leg_that_did_not_fill():
    port = FakePort(
        {"V1:X": quote(0, "V1:X", 99.9, 100), "V2:X": quote(0, "V2:X", 100.5, 100.6)}, fake_rules()
    )
    ex = ArbitrageExecutor(ArbitrageConfig("V1:X", "V2:X", D(100), min_profitability=D("0.002")))
    ex.id = "arb"
    ex.start(port)
    buy, sell = port.sent
    assert (buy["kind"], buy["limit"], buy["tif"], buy["qty"]) == (
        "limit",
        D("100.0"),
        "ioc",
        D(100),
    )
    assert (sell["kind"], sell["limit"], sell["tif"]) == ("limit", D("100.5"), "ioc")
    ex.on_fill(port, buy["handle"], ExecFill("V1:X", Side.BUY, D(100), D(100), D(0), 1))
    port.open.discard(buy["handle"])
    ex.on_order(port, buy["handle"], "filled")
    assert len(port.sent) == 2  # the sell leg is still working
    port.open.discard(sell["handle"])
    ex.on_order(port, sell["handle"], "canceled")  # the IOC sell found nothing
    hedge = port.sent[2]
    assert (hedge["symbol"], hedge["side"], hedge["qty"], hedge["kind"]) == (
        "V2:X",
        Side.SELL,
        D(100),
        "market",
    )
    ex.on_fill(port, hedge["handle"], ExecFill("V2:X", Side.SELL, D(100), D("99.8"), D(0), 2))
    port.open.discard(hedge["handle"])
    ex.on_order(port, hedge["handle"], "filled")
    assert ex.close_type is CloseType.COMPLETED
    assert ex.realized == D("-20.0")  # bought at 100, hedged out at 99.8


def test_arbitrage_sell_leg_on_hose_needs_inventory():
    hose = markets.get_market("vn.hose")
    rules = {"V1:X": fake_rules()["V1:X"], "HOSE:AAA": hose}
    quotes = {"V1:X": quote(0, "V1:X", 99, 100), "HOSE:AAA": quote(0, "HOSE:AAA", 101, 102)}
    cfg = ArbitrageConfig("V1:X", "HOSE:AAA", D(100))
    flat = ArbitrageExecutor(cfg)
    flat.start(FakePort(quotes, rules))
    assert (
        flat.close_type is CloseType.FAILED
        and flat.reason == "short selling not allowed on vn.hose"
    )
    held = ArbitrageExecutor(cfg)
    held.id = "held"
    held.start(FakePort(quotes, rules, {"HOSE:AAA": D(100)}))
    assert held.is_active


def test_arbitrage_and_xemm_configs_reject_bad_values():
    with pytest.raises(ValueError):
        ArbitrageConfig("V1:X", "V1:X", D(1))
    with pytest.raises(ValueError):
        ArbitrageConfig("V1:X", "V2:X", D(0))
    with pytest.raises(ValueError):
        XemmConfig("V1:X", "V1:X", "buy", D(1))
    with pytest.raises(ValueError):
        XemmConfig(
            "V1:X", "V2:X", "buy", D(1), target_profitability="0.01", max_profitability="0.005"
        )


# ------------------------------------------------------------------------------- XEMM


def xemm(**kwargs):
    return create_once(lambda: XemmExecutor(XemmConfig("V1:X", "V2:X", "buy", D(100), **kwargs)))


def test_xemm_quotes_the_closed_form_price_and_hedges_the_fill():
    events = [
        quote(1, "V1:X", "100.0", "100.2"), quote(1, "V2:X", "100.5", "100.6"),
        quote(2, "V1:X", "100.0", "100.2"), quote(2, "V2:X", "100.5", "100.6"),
        quote(3, "V1:X", "99.7", "99.9"), quote(3, "V2:X", "100.5", "100.6"),  # ask crosses
        quote(4, "V1:X", "99.7", "99.9"), quote(4, "V2:X", "100.5", "100.6"),
    ]  # fmt: skip
    rt, strategy = session(["V1:X", "V2:X"], xemm(), events)
    ex = strategy.orchestrator.get("xemm-1")
    fee = D("0.001")
    raw = D("100.5") * (1 - fee) / ((1 + fee) * (1 + D("0.003")))
    price = (raw / D("0.01")).to_integral_value("ROUND_FLOOR") * D("0.01")
    assert price == D("99.99")
    assert [(f.instrument, f.side, f.quantity, f.price) for f in rt.cache.fills()] == [
        ("V1:X", Side.BUY, D(100), price),
        ("V2:X", Side.SELL, D(100), D("100.5")),
    ]
    assert ex.close_type is CloseType.COMPLETED
    assert ex.realized == (D("100.5") - price) * 100
    assert ex.net_pnl == rt.accounting.cash - D(10**6)  # both legs are flat in cash terms
    assert ex.quotes_sent == 1


def test_xemm_replaces_a_quote_whose_profitability_left_the_band():
    events = [
        quote(1, "V1:X", "100.0", "100.2"), quote(1, "V2:X", "100.5", "100.6"),
        quote(2, "V1:X", "100.0", "100.2"), quote(2, "V2:X", "101.5", "101.6"),  # hedge side up
        quote(3, "V1:X", "100.0", "100.2"), quote(3, "V2:X", "101.5", "101.6"),
    ]  # fmt: skip
    rt, strategy = session(["V1:X", "V2:X"], xemm(), events)
    ex = strategy.orchestrator.get("xemm-1")
    assert ex.quotes_sent == 2  # the first quote turned too profitable (> 0.6 %) and was re-priced
    assert not rt.cache.fills()
    ex.stop(strategy.port)
    assert ex.close_type is CloseType.EARLY_STOP and not ex.is_active


# ------------------------------------------------------------------ time-limit fallback


class NoAtcPort(FakePort):
    """A venue that refuses at-close orders, immediately or after acknowledging them."""

    fresh = True

    def __init__(self, *args, accept=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.accept = accept

    def is_fresh(self, symbol):
        return self.fresh

    def submit(self, symbol, side, quantity, kind, **kw):
        if kind == "atc" and not self.accept:
            self.last_error = "ATC is not supported"
            return None
        return super().submit(symbol, side, quantity, kind, **kw)


@pytest.mark.parametrize("accept", [False, True])
def test_a_refused_at_close_time_exit_falls_back_to_one_market_exit(accept):
    from vietquant.backtest.executors import Barriers, PositionConfig, PositionExecutor

    port = NoAtcPort({"V1:X": quote(0, "V1:X", 99.9, 100)}, fake_rules(), accept=accept)
    ex = PositionExecutor(PositionConfig("V1:X", "buy", D(10), barriers=Barriers(time_limit=2)))
    ex.id = "p"
    ex.start(port)
    entry = port.sent[0]
    ex.on_fill(port, entry["handle"], ExecFill("V1:X", Side.BUY, D(10), D(100), D(0), 1))
    port.open.discard(entry["handle"])
    ex.update(port)  # elapsed 0 bars: the at-close order for the last holding bar goes out now
    if accept:
        atc = port.sent[-1]
        assert atc["kind"] == "atc"
        ex.on_order(port, atc["handle"], "rejected", "ATC is not supported")
        ex.on_order(port, atc["handle"], "rejected", "again")  # ignored: already handled
    markets = [o for o in port.sent if o["kind"] == "market" and o["side"] is Side.SELL]
    assert len(markets) == 1 and markets[0]["reduce_only"] and markets[0]["qty"] == D(10)
    ex.on_fill(port, markets[0]["handle"], ExecFill("V1:X", Side.SELL, D(10), D(101), D(0), 2))
    assert ex.close_type is CloseType.TIME_LIMIT and ex.realized == D(10)
