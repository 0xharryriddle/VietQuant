"""Fill policies, slippage models and participation caps through the bar engine."""

from __future__ import annotations

from decimal import Decimal

from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.execution import (
    FixedBpsSlippage,
    TouchFill,
    TransientImpact,
    VolumeShareSlippage,
)
from vietquant.backtest.strategy import Context, Strategy
from vietquant.core.domain import NS_PER_DAY, Bar, Instrument, Liquidity
from vietquant.data.bars import MarketData

D = Decimal


def bar(day, o, h, low, c, v=10_000) -> Bar:
    return Bar("A", day * NS_PER_DAY, D(o), D(h), D(low), D(c), D(v))


class Script(Strategy):
    name = "script"

    def __init__(self, actions) -> None:
        super().__init__()
        self.actions = actions

    def on_bar(self, ctx: Context) -> None:
        action = self.actions.get(ctx.ts_ns // NS_PER_DAY)
        if action:
            action(ctx)


def run(rows, actions, tick="0.01", **config):
    config.setdefault("initial_cash", D(1_000_000))
    return run_backtest(
        MarketData.from_bars(rows),
        {"A": Instrument("A", tick_size=D(tick))},
        Script(actions),
        BacktestConfig(**config),
    )


ROWS = [
    bar(1, 100, 101, 99, 100),
    bar(2, 100, 101, 98, 100),  # touches 98 exactly
    bar(3, 100, 101, 97, 100),  # goes through 98
]
BUY_98 = {1: lambda ctx: ctx.order("A", D(10), limit=D(98))}


def test_default_and_explicit_touch_agree_and_fill_on_the_touch():
    default = run(ROWS, BUY_98)
    explicit = run(ROWS, BUY_98, fill=TouchFill("touch"))
    assert default.fills == explicit.fills
    assert [(f.ts_ns // NS_PER_DAY, f.price, f.liquidity) for f in default.fills] == [
        (2, D(98), Liquidity.MAKER)
    ]


def test_through_waits_for_a_trade_through_the_limit():
    result = run(ROWS, BUY_98, fill=TouchFill("through"))
    assert [(f.ts_ns // NS_PER_DAY, f.price) for f in result.fills] == [(3, D(98))]


def test_prob_policy_is_reproducible_and_a_zero_probability_never_fills():
    never = run(ROWS, BUY_98, fill=TouchFill("prob", p=0.0, seed=1))
    assert never.fills == ()
    a = run(ROWS, BUY_98, fill=TouchFill("prob", p=0.5, seed=4))
    b = run(ROWS, BUY_98, fill=TouchFill("prob", p=0.5, seed=4))
    assert a.fills == b.fills


def test_queue_policy_partially_fills_a_resting_order_over_bars():
    rows = [bar(1, 100, 101, 99, 100)] + [bar(i, 101, 101, 97, 100, v=500) for i in (2, 3, 4)]
    actions = {1: lambda ctx: ctx.order("A", D(1000), limit=D(98))}
    result = run(
        rows,
        actions,
        tick="1",
        fill=TouchFill("queue", queue_ahead=D(40)),
        initial_cash=D(10_000_000),
    )
    # five levels 97..101 hold 100 shares each per bar. Bar 2: the 100 through the limit plus the
    # 60 left at the 98 level after the 40 queued ahead = 160; afterwards the queue is gone: 200.
    assert [f.quantity for f in result.fills] == [D(160), D(200), D(200)]
    assert all(f.price == D(98) and f.liquidity is Liquidity.MAKER for f in result.fills)


def test_type_participation_caps_market_and_limit_orders_separately():
    rows = [bar(1, 100, 101, 99, 100), bar(2, 100, 101, 99, 100, v=1000)]
    actions = {
        1: lambda ctx: (ctx.order("A", D(800)), ctx.order("A", D(800), limit=D(100))),
    }
    result = run(
        rows,
        actions,
        type_participation={"market": D("0.1"), "limit": D("0.3")},
        initial_cash=D(10**7),
    )
    # the market order takes 10% of the bar's 1000 shares; the limit order gets 30% minus that
    assert [f.quantity for f in result.fills] == [D(100), D(200)]


def test_slippage_models_run_through_the_engine_and_are_adverse():
    rows = [bar(i, 100, 110, 90, 100, v=10_000) for i in range(1, 6)]
    actions = {1: lambda ctx: ctx.order("A", D(500)), 3: lambda ctx: ctx.order("A", D(-500))}
    for model in (
        FixedBpsSlippage(D(10)),
        VolumeShareSlippage(),
        TransientImpact(kappa=D("0.2"), resilience=D(1)),
    ):
        result = run(rows, actions, slippage=model)
        buy, sell = result.fills
        assert buy.price > D(100) and sell.price < D(100)


def test_slip_types_and_auction_bps_reach_the_engine():
    rows = [bar(i, 100, 110, 90, 100) for i in range(1, 4)]
    actions = {1: lambda ctx: ctx.order("A", D(10), type="at_open")}
    base = run(rows, actions, slippage=FixedBpsSlippage(D(100)))
    assert base.fills[0].price == D(101)
    exempt = run(rows, actions, slippage=FixedBpsSlippage(D(100)), slip_types=("market",))
    assert exempt.fills[0].price == D(100)
    auction = run(rows, actions, slip_types=("market",), auction_bps=D(50))
    assert auction.fills[0].price == D("100.50")
