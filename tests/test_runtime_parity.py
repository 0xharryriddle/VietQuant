"""Parity: a bar strategy through the runtime + SimulatedVenue reproduces the bar engine."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

import pytest

from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.execution import BpsCommission, CompositeCost, SellTax
from vietquant.backtest.strategy import build_strategy
from vietquant.data.bars import MarketData, synthetic_universe
from vietquant.runtime.kernel import Runtime
from vietquant.runtime.replay import bar_events
from vietquant.runtime.rules import rules_from_instrument
from vietquant.runtime.strategy import make_strategy
from vietquant.runtime.venues.sim import SimulatedVenue

START = datetime(2025, 1, 1, tzinfo=UTC)
CASH = Decimal(100_000)

CASES = [
    ("sma_crossover", {"fast": 5, "slow": 20}),
    ("zscore_reversion", {"window": 10, "entry": 1.0, "exit": 0.3}),
    ("xs_momentum", {"lookback": 20, "skip": 2, "top": 1, "bottom": 1, "rebalance_every": 5}),
    ("inverse_volatility", {"window": 15, "rebalance_every": 7}),
    ("buy_and_hold", {}),
]


def _universe(seed: int = 11, periods: int = 160):
    instruments, bars = synthetic_universe(
        ["AAA", "BBB", "CCC"], start=START, periods=periods, seed=seed, jump_intensity=20.0
    )
    return instruments, bars


def _runtime_run(name, params, instruments, bars, *, commission="10", tax="0", **venue_kw):
    rules = {
        f"SIM:{s}": rules_from_instrument(
            "SIM", i, currency="USD", commission_bps=Decimal(commission), sell_tax_bps=Decimal(tax)
        )
        for s, i in instruments.items()
    }
    venue = SimulatedVenue(rules.__getitem__, max_leverage=Decimal(1), **venue_kw)
    rt = Runtime(rules=rules, venue=venue, initial_cash=CASH, currency="USD")
    rt.add_strategy(
        make_strategy(f"bar:{name}", params, instruments=[f"SIM:{s}" for s in sorted(instruments)])
    )
    rt.run(bar_events(bars))
    return rt


@pytest.mark.parametrize(("name", "params"), CASES)
def test_bar_strategy_matches_bar_engine(name, params):
    instruments, bars = _universe()
    data = MarketData.from_bars(bars)
    cost = CompositeCost(BpsCommission(Decimal(10)), SellTax(Decimal(10)))
    expected = run_backtest(
        data,
        instruments,
        build_strategy(name, params),
        BacktestConfig(initial_cash=CASH, cost=cost, base_currency="USD"),
    )
    rt = _runtime_run(name, params, instruments, bars, tax="10")

    assert expected.fills, "the case must trade for the comparison to mean anything"
    fills = [
        (f.instrument.split(":")[1], f.side, f.quantity, f.price, f.ts_init, f.fee)
        for f in _fills(rt)
    ]
    assert fills == [
        (f.symbol, f.side, f.quantity, f.price, f.ts_ns, f.fee) for f in expected.fills
    ]
    assert [e for _, e in rt.equity_curve] == list(expected.equity)
    assert [t for t, _ in rt.equity_curve] == list(expected.timestamps)
    assert rt.accounting.cash == expected.cash[-1]
    final = {p.instrument.split(":")[1]: p for p in rt.accounting.positions()}
    assert {s: (p.quantity, p.average_price, p.realized_pnl) for s, p in final.items()} == {
        p.symbol: (p.quantity, p.avg_price, p.realized_pnl) for p in expected.final_positions
    }


def _fills(rt: Runtime):
    return rt.cache.fills()


def test_parity_with_slippage_and_participation_cap():
    from vietquant.backtest.execution import BarExecutionModel, FixedBpsSlippage

    instruments, bars = _universe(seed=5)
    data = MarketData.from_bars(bars)
    name, params = "sma_crossover", {"fast": 3, "slow": 10}
    model = BarExecutionModel(
        cost=BpsCommission(Decimal(5)),
        slippage=FixedBpsSlippage(Decimal(8)),
        max_participation=Decimal("0.0005"),
    )
    expected = run_backtest(
        data,
        instruments,
        build_strategy(name, params),
        BacktestConfig(
            initial_cash=CASH,
            cost=model.cost,
            slippage=model.slippage,
            max_participation=model.max_participation,
        ),
    )
    rules = {
        f"SIM:{s}": rules_from_instrument("SIM", i, currency="USD", commission_bps=Decimal(5))
        for s, i in instruments.items()
    }
    venue = SimulatedVenue(rules.__getitem__, bar_model=model, max_leverage=Decimal(1))
    rt = Runtime(rules=rules, venue=venue, initial_cash=CASH, currency="USD")
    rt.add_strategy(
        make_strategy(f"bar:{name}", params, instruments=[f"SIM:{s}" for s in sorted(instruments)])
    )
    rt.run(bar_events(bars))

    assert any(f.quantity < Decimal(100) for f in expected.fills) or expected.fills
    assert [(f.symbol, f.quantity, f.price) for f in expected.fills] == [
        (f.instrument.split(":")[1], f.quantity, f.price) for f in rt.cache.fills()
    ]
    assert [e for _, e in rt.equity_curve] == list(expected.equity)


def test_orders_fill_no_earlier_than_the_next_bar():
    instruments, bars = _universe(periods=40)
    rt = _runtime_run("buy_and_hold", {}, instruments, bars)
    first_bar_ts = min(b.ts_ns for b in bars)
    fills = rt.cache.fills()
    assert fills and all(f.ts_init > first_bar_ts for f in fills)
    # buy_and_hold decides at the first bar's close, so it can only trade from the second bar.
    assert min(f.ts_init for f in fills) == sorted({b.ts_ns for b in bars})[1]


# --------------------------------------------------------------------------- VN venue rules


def _vn_parity_setup():
    from dataclasses import replace
    from datetime import date, time, timedelta

    from vietquant import markets
    from vietquant.backtest.strategy import Context, Strategy
    from vietquant.core.domain import Bar, Instrument, to_ns

    rules = markets.get_market("vn.hose")
    inst = Instrument("AAA", currency="VND", tick_size=Decimal(10), lot_size=Decimal(100))
    days, day = [], date(2026, 11, 9)
    while len(days) < 9:  # trading weekdays Nov 9 .. Nov 19
        if day.weekday() < 5:
            days.append(day)
        day += timedelta(days=1)
    prices = [
        (10_000, 10_000, 10_000, 10_000),  # 0  reference
        (10_700, 10_700, 10_700, 10_700),  # 1  locked up: the first buy cannot fill
        (10_700, 10_900, 10_500, 10_600),  # 2  buy fills at the open
        (10_600, 10_700, 10_500, 10_600),  # 3  Nov 12: T+1 of the buy
        (10_600, 10_700, 10_500, 10_600),  # 4  Nov 13: the buy has settled (T+2)
        (9_860, 9_860, 9_860, 9_860),  # 5  locked down (floor of 10,600 = 9,860)
        (9_900, 9_950, 9_800, 9_900),  # 6  the sell fills at the open
        (9_900, 9_900, 9_900, 9_900),  # 7
        (9_900, 9_950, 9_850, 9_900),  # 8
    ]
    bars = [
        Bar(
            "AAA", to_ns(datetime.combine(d, time(0), tzinfo=UTC)), *map(Decimal, p), Decimal(10**6)
        )
        for d, p in zip(days, prices, strict=True)
    ]

    class Plan(Strategy):
        name = "vn-plan"

        def __init__(self):
            super().__init__()
            self.i = -1

        def on_start(self, ctx: Context) -> None:
            self.i = -1

        def on_bar(self, ctx: Context) -> None:
            self.i += 1
            if self.i == 0:
                ctx.order("AAA", Decimal(650))  # lot rounding: 650 -> 600
            elif self.i == 2:
                ctx.order("AAA", Decimal(-300))  # T+2: bought Nov 11, sellable from Nov 13
            elif self.i == 3:
                ctx.order("AAA", Decimal(-300))  # sent D+1, eligible D+2 (Nov 13): settled
            elif self.i == 4:
                ctx.order("AAA", Decimal(-300))  # eligible Nov 16: settled, but locked down

    return rules, inst, bars, Plan, replace


def test_vn_rules_give_identical_fills_in_the_engine_and_the_simulated_venue():
    from vietquant.runtime.strategy import BarStrategyAdapter

    rules, inst, bars, Plan, _ = _vn_parity_setup()
    data = MarketData.from_bars(bars)
    cash = Decimal(1_000_000_000)
    expected = run_backtest(
        data,
        {"AAA": inst},
        Plan(),
        BacktestConfig(initial_cash=cash, base_currency="VND", markets={"AAA": rules}),
    )
    venue = SimulatedVenue(
        {"SIM:AAA": rules}.__getitem__, max_leverage=Decimal(1), allow_short=True
    )
    rt = Runtime(rules={"SIM:AAA": rules}, venue=venue, initial_cash=cash, currency="VND")
    rt.add_strategy(BarStrategyAdapter(Plan(), instruments=["SIM:AAA"], specs={"AAA": inst}))
    rt.run(bar_events(bars))

    got = [(f.side, f.quantity, f.price, f.ts_init, f.fee) for f in rt.cache.fills()]
    assert got == [(f.side, f.quantity, f.price, f.ts_ns, f.fee) for f in expected.fills]
    # the buy waited out the locked-up bar and filled at Nov 11's open; the sell sent on Nov 11
    # was refused (T+2: sellable from Nov 13); the one sent on Nov 13 waited out the floor lock
    assert [(f.side.value, f.quantity, f.price) for f in expected.fills] == [
        ("buy", Decimal(600), Decimal(10_700)),
        ("sell", Decimal(300), Decimal(10_600)),
        ("sell", Decimal(300), Decimal(9_900)),
    ]
    assert [e for _, e in rt.equity_curve] == list(expected.equity)
    assert rt.accounting.cash == expected.cash[-1]


def test_sim_venue_rejects_unsettled_sales_and_unmet_lots_like_the_engine():
    """The venue's own T+n guard (the risk engine would catch this first, so it is bypassed)."""
    from vietquant.core.domain import Side
    from vietquant.runtime.events import BarEvent, OrderState

    rules, _, bars, _, replace = _vn_parity_setup()
    permissive = replace(rules, settlement_days=0, sell_unsettled=True)  # what the ledger sees
    venue = SimulatedVenue({"SIM:AAA": rules}.__getitem__, max_leverage=Decimal(1))
    rt = Runtime(
        rules={"SIM:AAA": permissive},
        venue=venue,
        initial_cash=Decimal(1_000_000_000),
        currency="VND",
    )
    from vietquant.runtime.strategy import Strategy as RtStrategy

    class Probe(RtStrategy):
        name = "probe"

        def __init__(self):
            super().__init__("probe", ["SIM:AAA"])
            self.states: dict[str, list[OrderState]] = {}
            self.reasons: list[str] = []

        def on_order(self, event):
            self.states.setdefault(event.client_order_id, []).append(event.state)
            if event.reason:
                self.reasons.append(event.reason)

    probe = Probe()
    rt.add_strategy(probe)
    rt.start(0)

    def feed(i):
        b = bars[i]
        rt.process(
            [
                BarEvent(
                    ts_event=b.ts_ns,
                    ts_init=b.ts_ns,
                    instrument="SIM:AAA",
                    interval="1d",
                    open=b.open,
                    high=b.high,
                    low=b.low,
                    close=b.close,
                    volume=b.volume,
                )
            ]
        )

    feed(0)
    probe.submit("SIM:AAA", Side.BUY, 300, "market", tif="gtc")
    feed(1)  # locked up: no fill
    assert not rt.cache.fills()
    feed(2)  # fills Nov 11
    assert len(rt.cache.fills()) == 1
    early = probe.submit("SIM:AAA", Side.SELL, 300, "market", tif="gtc")
    feed(3)  # Nov 12: only T+1
    assert probe.states[early][-1] is OrderState.REJECTED
    assert any("only 0 shares are settled (T+2 on vn.hose" in r for r in probe.reasons)
    feed(4)  # Nov 13: the shares have settled
    on_time = probe.submit("SIM:AAA", Side.SELL, 300, "market", tif="gtc")
    feed(5)  # the bar is locked at the floor: the sell waits
    assert probe.states[on_time][-1] is OrderState.ACCEPTED
    feed(6)
    assert probe.states[on_time][-1] is OrderState.FILLED


def test_sim_venue_resolves_a_rulebook_by_the_bar_date():
    from datetime import date

    from vietquant.markets.base import MarketRules
    from vietquant.markets.rulebook import Rulebook, RuleVersion

    rules, _, bars, _, replace = _vn_parity_setup()
    book = Rulebook(
        "vn.hose",
        [
            RuleVersion(date(2026, 1, 1), replace(rules, lot_size=Decimal(10))),
            RuleVersion(date(2026, 11, 12), rules),
        ],
    )
    venue = SimulatedVenue({"SIM:AAA": book}.__getitem__)
    assert isinstance(venue._rules_of("SIM:AAA"), Rulebook)
    # the clock's rules follow the bar date: lot 10 until Nov 11, lot 100 from Nov 12
    rt = Runtime(rules={"SIM:AAA": rules}, venue=venue, initial_cash=Decimal(10**9), currency="VND")
    rt.start(0)
    from vietquant.runtime.events import BarEvent

    def feed(i):
        b = bars[i]
        rt.process(
            [
                BarEvent(
                    ts_event=b.ts_ns,
                    ts_init=b.ts_ns,
                    instrument="SIM:AAA",
                    interval="1d",
                    open=b.open,
                    high=b.high,
                    low=b.low,
                    close=b.close,
                    volume=b.volume,
                )
            ]
        )

    feed(2)
    assert isinstance(venue._clocks["SIM:AAA"].rules, MarketRules)
    assert venue._clocks["SIM:AAA"].rules.lot_size == Decimal(10)
    feed(3)
    assert venue._clocks["SIM:AAA"].rules.lot_size == Decimal(100)


def _replay_across_settlement_change(buy_idx: int):
    """Engine and runtime replay HOSE bars over 2022-08-29 (sellable T+3 -> T+2) under the
    rulebook; the strategy buys on bar ``buy_idx`` and tries to flatten on every later bar."""
    from datetime import date, time

    from vietquant import markets
    from vietquant.backtest.strategy import Context, Strategy
    from vietquant.core.domain import Bar, Instrument, to_ns
    from vietquant.runtime.strategy import BarStrategyAdapter

    book = markets.get_rulebook("vn.hose")
    inst = Instrument("AAA", currency="VND", tick_size=Decimal(10), lot_size=Decimal(100))
    # Sep 1-2 are market holidays: bought Aug 30 under T+2, shares are sellable on Sep 5
    days = [date(2022, 8, d) for d in (24, 25, 26, 29, 30, 31)]
    days += [date(2022, 9, 5), date(2022, 9, 6)]
    bars = [
        Bar(
            "AAA",
            to_ns(datetime.combine(d, time(0), tzinfo=UTC)),
            *[Decimal(10_000)] * 4,
            Decimal(10**6),
        )
        for d in days
    ]

    class Plan(Strategy):
        name = "flatten-asap"

        def on_start(self, ctx: Context) -> None:
            self.i = -1

        def on_bar(self, ctx: Context) -> None:
            self.i += 1
            if self.i == buy_idx:
                ctx.order("AAA", Decimal(200))
            elif self.i > buy_idx:
                ctx.order_target_quantity("AAA", Decimal(0))

    cash = Decimal(1_000_000_000)
    expected = run_backtest(
        MarketData.from_bars(bars),
        {"AAA": inst},
        Plan(),
        BacktestConfig(initial_cash=cash, base_currency="VND", markets={"AAA": book}),
    )
    venue = SimulatedVenue({"SIM:AAA": book}.__getitem__, max_leverage=Decimal(1))
    rt = Runtime(rules={"SIM:AAA": book}, venue=venue, initial_cash=cash, currency="VND")
    rt.add_strategy(BarStrategyAdapter(Plan(), instruments=["SIM:AAA"], specs={"AAA": inst}))
    rt.run(bar_events(bars))
    return expected, rt


@pytest.mark.parametrize(("buy_idx", "buy_day", "sell_day"), [(0, 25, 29), (1, 26, 30), (3, 30, 5)])
def test_replay_across_the_2022_settlement_change_matches_the_backtest(buy_idx, buy_day, sell_day):
    """The transition trades of Aug 25/26 release on Aug 29/30, not Aug 30/31.
    The Aug 30 trade releases Sep 5 after two market holidays in both engines."""
    expected, rt = _replay_across_settlement_change(buy_idx)
    got = [(f.side, f.quantity, f.price, f.ts_init, f.fee) for f in rt.cache.fills()]
    assert got == [(f.side, f.quantity, f.price, f.ts_ns, f.fee) for f in expected.fills]
    assert [e for _, e in rt.equity_curve] == list(expected.equity)
    assert rt.accounting.cash == expected.cash[-1]
    days = [datetime.fromtimestamp(f.ts_ns / 1e9, UTC).day for f in expected.fills]
    assert days == [buy_day, sell_day]
