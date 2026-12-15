"""Bar engine vs runtime simulated venue: the order boards, hedging, reject_prob and baskets must
produce identical fills, equity and cash."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import pytest

from vietquant import markets
from vietquant.backtest.boards import BlockFill, Boards, NegotiatedBoard, OddLotBoard, PloBoard
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.execution import BarExecutionModel, BpsCommission
from vietquant.backtest.strategy import Context, Strategy
from vietquant.core.domain import Bar, Instrument, to_ns
from vietquant.data.bars import MarketData, synthetic_universe
from vietquant.runtime.kernel import Runtime
from vietquant.runtime.replay import bar_events
from vietquant.runtime.rules import rules_from_instrument
from vietquant.runtime.strategy import BarStrategyAdapter
from vietquant.runtime.venues.sim import RulesCost, SimulatedVenue

D = Decimal


def _bars(rows, vol=10**6, symbol="AAA", start=date(2026, 11, 9)):
    out, day = [], start
    for row in rows:
        while day.weekday() >= 5:
            day += timedelta(days=1)
        stamp = to_ns(datetime(day.year, day.month, day.day, tzinfo=UTC))
        out.append(Bar(symbol, stamp, *map(D, row), D(vol)))
        day += timedelta(days=1)
    return out


class Script(Strategy):
    name = "script"

    def __init__(self, steps) -> None:
        super().__init__()
        self.steps, self.i = steps, -1

    def on_start(self, ctx: Context) -> None:
        self.i = -1

    def on_bar(self, ctx: Context) -> None:
        self.i += 1
        step = self.steps.get(self.i)
        if step is not None:
            step(ctx)


def _compare(
    bars,
    instruments,
    steps,
    rules,
    cash,
    *,
    config=None,
    venue=None,
    symbols=("AAA",),
    cash_too=True,
):
    """Run ``steps`` through the engine and through the runtime; assert identical outcomes."""
    config = config or {}
    expected = run_backtest(
        MarketData.from_bars(bars),
        instruments,
        Script(steps),
        BacktestConfig(
            initial_cash=cash,
            base_currency="VND",
            markets={s: rules[f"SIM:{s}"] for s in symbols} if rules else {},
            **config,
        ),
    )
    venue_kwargs = venue or {}
    sim = SimulatedVenue(rules.__getitem__, **venue_kwargs)
    rt = Runtime(rules=rules, venue=sim, initial_cash=cash, currency="VND")
    rt.add_strategy(
        BarStrategyAdapter(
            Script(steps), instruments=[f"SIM:{s}" for s in symbols], specs=instruments
        )
    )
    rt.run(bar_events(bars))
    got = [
        (f.instrument.split(":")[1], f.side, f.quantity, f.price, f.ts_init, f.fee)
        for f in rt.cache.fills()
    ]
    assert got == [(f.symbol, f.side, f.quantity, f.price, f.ts_ns, f.fee) for f in expected.fills]
    assert [e for _, e in rt.equity_curve] == list(expected.equity)
    if cash_too:
        assert rt.accounting.cash == expected.cash[-1]
    return expected, sim


ROWS = [
    (10_000, 10_000, 10_000, 10_000),
    (10_000, 10_200, 9_900, 10_100),
    (10_100, 10_300, 10_000, 10_250),
    (10_250, 10_400, 10_100, 10_150),
    (10_150, 10_300, 10_000, 10_200),
    (10_200, 10_300, 10_100, 10_250),
]
INST = Instrument("AAA", currency="VND", tick_size=D(1), lot_size=D(1))
CASH = D(10**10)


def _vn(market: str):
    rules = markets.get_market(market)
    return {"SIM:AAA": rules}, rules


def test_plo_matches() -> None:
    rules, _ = _vn("vn.hnx")
    boards = Boards(plo=PloBoard(participation=D("0.0001")))  # 100 shares per 1M-volume bar
    steps = {
        0: lambda c: c.order("AAA", D(300), type="plo"),
        3: lambda c: c.order("AAA", D(200), type="plo"),
    }
    expected, _ = _compare(
        _bars(ROWS),
        {"AAA": INST},
        steps,
        rules,
        CASH,
        config={"boards": boards},
        venue={"boards": boards},
    )
    assert len(expected.fills) >= 4 and {f.price for f in expected.fills} <= {D(r[3]) for r in ROWS}


def test_negotiated_matches() -> None:
    rules, _ = _vn("vn.hose")
    boards = Boards(
        negotiated=NegotiatedBoard(block=BlockFill(discount_bps=D(50), cap_adv=D("0.015")))
    )
    steps = {
        0: lambda c: c.order("AAA", D(20_000), limit=D(10_200), type="negotiated"),
        2: lambda c: c.order("AAA", D(25_000), limit=D(10_400), type="negotiated"),
        4: lambda c: c.order("AAA", D(10_000), limit=D(10_100), type="negotiated"),  # too small
    }
    expected, _ = _compare(
        _bars(ROWS),
        {"AAA": INST},
        steps,
        rules,
        CASH,
        config={"boards": boards},
        venue={"boards": boards},
    )
    assert len(expected.fills) >= 3
    assert {o.status.value for o in expected.orders} >= {"filled", "rejected"}


def test_odd_lot_matches() -> None:
    rules, _ = _vn("vn.hose")
    boards = Boards(odd_lot=OddLotBoard(discount_bps=D(30), participation=D("0.00004")))
    steps = {
        0: lambda c: c.order("AAA", D(90), limit=D(10_100)),
        2: lambda c: c.order("AAA", D(30), limit=D(10_300)),
    }
    expected, _ = _compare(
        _bars(ROWS),
        {"AAA": INST},
        steps,
        rules,
        CASH,
        config={"boards": boards},
        venue={"boards": boards},
    )
    assert len(expected.fills) >= 3
    assert all(f.quantity <= 40 for f in expected.fills)  # the odd-lot cap: 4% of 1,000


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_reject_prob_matches(seed: int) -> None:
    instruments, bars = synthetic_universe(
        ["AAA", "BBB"], start=datetime(2025, 1, 1, tzinfo=UTC), periods=80, seed=7
    )
    rules = {
        f"SIM:{s}": rules_from_instrument("SIM", i, currency="USD", commission_bps=D(10))
        for s, i in instruments.items()
    }

    def buy_every_bar(ctx: Context) -> None:
        for s in ctx.symbols:
            ctx.order(s, D(10))

    steps = {i: buy_every_bar for i in range(60)}
    expected = run_backtest(
        MarketData.from_bars(bars),
        instruments,
        Script(steps),
        BacktestConfig(
            initial_cash=D(10**8),
            cost=BpsCommission(D(10)),
            reject_prob=0.35,
            reject_seed=seed,
        ),
    )
    sim = SimulatedVenue(rules.__getitem__, reject_prob=0.35, reject_seed=seed)
    rt = Runtime(rules=rules, venue=sim, initial_cash=D(10**8), currency="USD")
    rt.add_strategy(
        BarStrategyAdapter(
            Script(steps), instruments=[f"SIM:{s}" for s in sorted(instruments)], specs=instruments
        )
    )
    rt.run(bar_events(bars))
    got = [
        (f.instrument.split(":")[1], f.side, f.quantity, f.price, f.ts_init, f.fee)
        for f in rt.cache.fills()
    ]
    assert got == [(f.symbol, f.side, f.quantity, f.price, f.ts_ns, f.fee) for f in expected.fills]
    rejected = sum(o.status.value == "rejected" for o in expected.orders)
    assert 20 < rejected < len(expected.orders) - 20


def test_hedging_matches() -> None:
    fut = markets.get_market("vn.vn30f")
    inst = Instrument(
        "AAA", currency="VND", tick_size=D("0.1"), lot_size=D(1), multiplier=D(100_000)
    )
    rows = (
        [(1_300, 1_305, 1_295, 1_300)] * 2
        + [(1_300, 1_310, 1_290, 1_305)] * 3
        + [(1_305, 1_312, 1_300, 1_310)] * 3
    )
    steps = {
        0: lambda c: c.order("AAA", D(3)),
        1: lambda c: c.order("AAA", D(-2)),
        3: lambda c: c.order("AAA", D(-3), reduce_only=True),
        4: lambda c: c.order("AAA", D(2), reduce_only=True),
        5: lambda c: c.order("AAA", D(1)),
    }
    expected, sim = _compare(
        _bars(rows),
        {"AAA": inst},
        steps,
        {"SIM:AAA": fut},
        D(300_000_000),
        config={"oms": "hedging", "max_leverage": D(1)},
        venue={"oms": "hedging", "max_leverage": D(1)},
        cash_too=False,  # the engine books futures cash only with a ``futures`` config
    )
    assert expected.hedge_legs == (("AAA", D(1), D(0)),)
    assert sim.legs("SIM:AAA") == (D(1), D(0))
    assert len(expected.fills) == 5


def test_hedging_leverage_matches_a_rejected_plain_sell() -> None:
    fut = markets.get_market("vn.vn30f")
    inst = Instrument(
        "AAA", currency="VND", tick_size=D("0.1"), lot_size=D(1), multiplier=D(100_000)
    )
    rows = [(1_300, 1_305, 1_295, 1_300)] * 5
    steps = {0: lambda c: c.order("AAA", D(4)), 1: lambda c: c.order("AAA", D(-4))}
    expected, _ = _compare(
        _bars(rows),
        {"AAA": inst},
        steps,
        {"SIM:AAA": fut},
        D(100_000_000),
        config={"oms": "hedging", "max_leverage": D(1)},
        venue={"oms": "hedging", "max_leverage": D(1)},
        cash_too=False,  # the engine books futures cash only with a ``futures`` config
    )
    assert len(expected.fills) == 1  # the plain sell would open a short beyond the margin


def _basket_setup(seed: int):
    instruments, bars = synthetic_universe(
        ["AAA", "BBB", "CCC"], start=datetime(2025, 1, 1, tzinfo=UTC), periods=60, seed=seed
    )
    rules = {
        f"SIM:{s}": rules_from_instrument("SIM", i, currency="USD", commission_bps=D(10))
        for s, i in instruments.items()
    }
    return instruments, bars, rules


@pytest.mark.parametrize("seed", [4, 9])
def test_all_or_none_basket_matches(seed: int) -> None:
    instruments, bars, rules = _basket_setup(seed)
    volumes = sorted({b.volume for b in bars})
    cap = D("0.5") / D(2) * volumes[len(volumes) // 2]  # about half the bars can fill a leg
    share = D("0.02")
    size = (volumes[len(volumes) // 2] * share).to_integral_value()

    def combo(ctx: Context) -> None:
        legs = [("AAA", size), ("BBB", -size), ("CCC", size)]
        ctx.basket(legs, all_or_none=True, tif="day")

    steps = {i: combo for i in range(0, 50, 3)}
    model = BarExecutionModel(cost=RulesCost(rules.__getitem__), max_participation=share)
    expected = run_backtest(
        MarketData.from_bars(bars),
        instruments,
        Script(steps),
        BacktestConfig(
            initial_cash=D(10**9),
            cost=BpsCommission(D(10)),
            max_participation=share,
        ),
    )
    sim = SimulatedVenue(rules.__getitem__, bar_model=model, fee_model=None)
    rt = Runtime(rules=rules, venue=sim, initial_cash=D(10**9), currency="USD")
    rt.add_strategy(
        BarStrategyAdapter(
            Script(steps), instruments=[f"SIM:{s}" for s in sorted(instruments)], specs=instruments
        )
    )
    rt.run(bar_events(bars))
    got = [
        (f.instrument.split(":")[1], f.side, f.quantity, f.price, f.ts_init)
        for f in rt.cache.fills()
    ]
    assert got == [(f.symbol, f.side, f.quantity, f.price, f.ts_ns) for f in expected.fills]
    assert [e for _, e in rt.equity_curve] == list(expected.equity)
    assert len(expected.fills) % 3 == 0 and expected.fills, "baskets fill whole or not at all"
    assert cap > 0
    assert [(b.group_id, b.status) for b in sim.baskets()] == [
        (b.group_id, b.status) for b in expected.baskets
    ]
    assert [b.pnl for b in sim.baskets()] == [b.pnl for b in expected.baskets]


def test_hedging_target_orders_match() -> None:
    fut = markets.get_market("vn.vn30f")
    inst = Instrument(
        "AAA", currency="VND", tick_size=D("0.1"), lot_size=D(1), multiplier=D(100_000)
    )
    rows = (
        [(1_300, 1_305, 1_295, 1_300)] * 2
        + [(1_300, 1_310, 1_290, 1_305)] * 3
        + [(1_305, 1_312, 1_300, 1_310)] * 4
    )
    steps = {
        0: lambda c: c.order("AAA", D(3)),
        1: lambda c: c.order("AAA", D(-2)),
        3: lambda c: c.order_target_quantity("AAA", D(0)),
        5: lambda c: c.order_target_quantity("AAA", D(-2)),
    }
    settings = {"oms": "hedging", "max_leverage": D(1)}
    expected, sim = _compare(
        _bars(rows), {"AAA": inst}, steps, {"SIM:AAA": fut}, D(300_000_000),
        config=settings, venue=settings, cash_too=False,
    )  # fmt: skip
    assert len(expected.fills) == 4 and expected.hedge_legs == (("AAA", D(0), D(2)),)
    assert sim.legs("SIM:AAA") == (D(0), D(2))
