from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.execution import (
    BarExecutionModel,
    BpsCommission,
    CompositeCost,
    FixedBpsSlippage,
    NoSlippage,
    PerUnitCommission,
    SellTax,
    SquareRootImpact,
)
from vietquant.backtest.strategy import (
    STRATEGIES,
    BuyAndHold,
    Context,
    CrossSectionalMomentum,
    InverseVolatility,
    SmaCrossover,
    Strategy,
    ZScoreMeanReversion,
    build_strategy,
)
from vietquant.core.domain import (
    NS_PER_DAY,
    Bar,
    Instrument,
    Liquidity,
    OrderStatus,
    Side,
    TimeInForce,
)
from vietquant.data.bars import MarketData, synthetic_universe

D = Decimal
DAY = NS_PER_DAY


def bar(symbol: str, day: int, o: str, h: str, low: str, c: str, v: str = "1000") -> Bar:
    return Bar(symbol, day * DAY, D(o), D(h), D(low), D(c), D(v))


def flat_bar(symbol: str, day: int, price: str, v: str = "1000") -> Bar:
    return bar(symbol, day, price, price, price, price, v)


class Scripted(Strategy):
    """Runs ``actions[day]`` (day = ts / one day) in on_bar; records fills."""

    name = "scripted"

    def __init__(self, actions: dict[int, Callable[[Context], None]]) -> None:
        super().__init__()
        self.actions = actions
        self.fill_ts: list[int] = []

    def on_bar(self, ctx: Context) -> None:
        action = self.actions.get(ctx.ts_ns // DAY)
        if action:
            action(ctx)

    def on_fill(self, ctx: Context, fill) -> None:
        self.fill_ts.append(fill.ts_ns)


def run(bars, actions, *, instruments=None, **config):
    data = MarketData.from_bars(bars)
    instruments = instruments or {s: Instrument(s) for s in data.symbols}
    config.setdefault("initial_cash", D(10_000))
    strategy = Scripted(actions)
    return run_backtest(data, instruments, strategy, BacktestConfig(**config)), strategy


def buy(symbol: str, qty: str, **kwargs):
    return lambda ctx: ctx.order(symbol, D(qty), **kwargs)


def sell(symbol: str, qty: str, **kwargs):
    return lambda ctx: ctx.order(symbol, -D(qty), **kwargs)


def trending(symbol: str = "A", closes=("100", "101", "102", "103")):
    return [bar(symbol, i + 1, c, str(D(c) + 2), str(D(c) - 2), c) for i, c in enumerate(closes)]


# --- timing contract ---------------------------------------------------------------


def test_orders_execute_at_next_bar_open():
    bars = [
        bar("A", 1, "100", "101", "99", "100"),
        bar("A", 2, "103", "105", "102", "104"),
        bar("A", 3, "106", "107", "105", "106"),
    ]
    result, strategy = run(bars, {1: buy("A", "10")})
    (fill,) = result.fills
    assert fill.ts_ns == 2 * DAY and fill.price == D("103")
    assert strategy.fill_ts == [2 * DAY]
    (record,) = result.orders
    assert record.order.ts_ns == DAY
    assert (record.status, record.filled_quantity, record.avg_price) == (
        OrderStatus.FILLED,
        D("10"),
        D("103"),
    )
    assert result.equity == (
        D("10000"),
        D("10000") + 10 * (104 - 103),
        D("10000") + 10 * (106 - 103),
    )


def test_order_from_last_bar_stays_unfilled_and_is_reported():
    result, _ = run(trending(), {4: buy("A", "1")})
    assert result.fills == ()
    assert result.orders[0].reason == "unfilled at end of data"
    assert any("unfilled" in w for w in result.warnings)


def test_buy_and_hold_equity_matches_hand_computation():
    bars = [
        bar("A", 1, "100", "100", "100", "100"),
        bar("A", 2, "102", "106", "101", "105"),
        bar("A", 3, "106", "111", "105", "110"),
    ]
    data = MarketData.from_bars(bars)
    result = run_backtest(
        data,
        {"A": Instrument("A")},
        BuyAndHold(gross=0.5),
        BacktestConfig(initial_cash=D(10_000)),
    )
    # target 5000 at close 100 -> 50 shares, filled at open 102
    (fill,) = result.fills
    assert (fill.quantity, fill.price) == (D("50"), D("102"))
    assert result.cash[-1] == D("10000") - 50 * 102
    assert result.equity == (D("10000"), D("4900") + 50 * 105, D("4900") + 50 * 110)
    assert result.benchmark_equity == (D("10000"), D("10500"), D("11000"))
    assert result.weights[1] == {"A": pytest.approx(5250 / 10150)}


def test_benchmark_equal_weight_and_single_symbol():
    bars = [
        flat_bar("A", 1, "100"),
        flat_bar("A", 2, "110"),
        flat_bar("B", 1, "50"),
        flat_bar("B", 2, "45"),
    ]
    data = MarketData.from_bars(bars)
    instruments = {s: Instrument(s) for s in data.symbols}
    idle = Scripted({})
    both = run_backtest(data, instruments, idle, BacktestConfig(initial_cash=D(1000)))
    assert both.benchmark_equity == (D("1000"), D("1000"))  # 500*1.1 + 500*0.9
    only_a = run_backtest(
        data, instruments, idle, BacktestConfig(initial_cash=D(1000), benchmark="A")
    )
    assert only_a.benchmark_equity == (D("1000"), D("1100"))
    with pytest.raises(ValueError):
        run_backtest(data, instruments, idle, BacktestConfig(benchmark="ZZZ"))


# --- no lookahead ------------------------------------------------------------------


def synthetic(periods: int = 160, symbols: int = 5, seed: int = 3):
    names = [f"S{i}" for i in range(symbols)]
    start = datetime(2020, 1, 1, tzinfo=UTC)
    return synthetic_universe(names, start=start, periods=periods, seed=seed)


def corrupt_after(bars: list[Bar], cutoff_ts: int) -> list[Bar]:
    return [
        Bar(b.symbol, b.ts_ns, b.open * 3, b.high * 3, b.low * 3, b.close * 3, b.volume + 7)
        if b.ts_ns > cutoff_ts
        else b
        for b in bars
    ]


@pytest.mark.parametrize(
    "factory",
    [
        lambda: SmaCrossover(5, 20),
        lambda: ZScoreMeanReversion(window=10, entry=1.0, exit=0.3),
        lambda: CrossSectionalMomentum(lookback=20, skip=2, top=2, bottom=1, rebalance_every=5),
        lambda: InverseVolatility(window=15, rebalance_every=7),
    ],
)
def test_future_mutation_does_not_change_past_fills_or_equity(factory):
    instruments, bars = synthetic()
    cutoff = MarketData.from_bars(bars).timeline[100]
    config = BacktestConfig(initial_cash=D(1_000_000), cost=BpsCommission(D(5)))
    base = run_backtest(MarketData.from_bars(bars), instruments, factory(), config)
    altered = run_backtest(
        MarketData.from_bars(corrupt_after(bars, cutoff)), instruments, factory(), config
    )

    past = [i for i, t in enumerate(base.timestamps) if t <= cutoff]
    assert [base.equity[i] for i in past] == [altered.equity[i] for i in past]
    base_fills = [f for f in base.fills if f.ts_ns <= cutoff]
    assert base_fills and base_fills == [f for f in altered.fills if f.ts_ns <= cutoff]
    assert base.equity != altered.equity  # the mutation is visible after the cutoff


def test_context_exposes_only_data_up_to_now():
    seen = {}

    def inspect(ctx: Context) -> None:
        seen[ctx.ts_ns] = (ctx.history("A", 10), ctx.price("A"), ctx.history("A", 1, "volume"))

    bars = trending(closes=("100", "101", "102", "103"))
    run(bars, {i: inspect for i in range(1, 5)})
    assert seen[2 * DAY][0] == [D("100"), D("101")]
    assert seen[2 * DAY][1] == D("101")
    assert all(h[-1] == p for h, p, _ in seen.values())
    assert [len(h) for h, _, _ in seen.values()] == [1, 2, 3, 4]


# --- limit orders ------------------------------------------------------------------


def limit_scenario(side_action, next_bar):
    bars = [flat_bar("A", 1, "100"), next_bar, bar("A", 3, "100", "100", "100", "100")]
    return run(bars, {1: side_action})


def test_limit_buy_fills_at_limit_when_range_crosses_it():
    result, _ = limit_scenario(
        buy("A", "10", limit=D("99")), bar("A", 2, "100", "101", "98", "100")
    )
    (fill,) = result.fills
    assert fill.price == D("99") and fill.liquidity is Liquidity.MAKER


def test_limit_buy_marketable_fills_at_open():
    result, _ = limit_scenario(
        buy("A", "10", limit=D("101")), bar("A", 2, "100", "102", "98", "100")
    )
    (fill,) = result.fills
    assert fill.price == D("100") and fill.liquidity is Liquidity.TAKER


def test_limit_sell_fills_at_max_of_open_and_limit():
    through = bar("A", 2, "100", "103", "99", "100")
    result, _ = limit_scenario(sell("A", "5", limit=D("102")), through)
    assert result.fills[0].price == D("102")
    gap_up = bar("A", 2, "104", "105", "103", "104")
    result, _ = limit_scenario(sell("A", "5", limit=D("102")), gap_up)
    assert result.fills[0].price == D("104")


def test_unreached_limit_rests_gtc_and_fills_later():
    bars = [
        flat_bar("A", 1, "100"),
        bar("A", 2, "100", "101", "99", "100"),
        bar("A", 3, "98", "99", "96", "97"),
    ]
    result, _ = run(bars, {1: buy("A", "10", limit=D("97"))})
    (fill,) = result.fills
    assert fill.ts_ns == 3 * DAY and fill.price == D("97")


def test_limit_price_is_snapped_passively_to_tick():
    bars = [flat_bar("A", 1, "100"), bar("A", 2, "100", "101", "98", "100")]
    result, _ = run(bars, {1: buy("A", "1", limit=D("99.009"))})
    assert result.orders[0].order.limit_price == D("99.00")


# --- time in force, participation, missing bars ---------------------------------------


def test_day_order_expires_after_receiving_bar():
    bars = [
        flat_bar("A", 1, "100"),
        bar("A", 2, "100", "101", "99", "100"),
        bar("A", 3, "96", "97", "95", "96"),
    ]
    result, _ = run(bars, {1: buy("A", "10", limit=D("97"), tif=TimeInForce.DAY)})
    assert result.fills == ()
    assert result.orders[0].status is OrderStatus.EXPIRED


def test_ioc_cancels_unfilled_remainder():
    bars = [
        flat_bar("A", 1, "10"),
        flat_bar("A", 2, "10", v="100"),
        flat_bar("A", 3, "10", v="100"),
    ]
    result, _ = run(bars, {1: buy("A", "60", tif=TimeInForce.IOC)}, max_participation=D("0.25"))
    assert [f.quantity for f in result.fills] == [D("25")]
    assert result.orders[0].status is OrderStatus.CANCELLED


def test_fok_requires_full_fill():
    bars = [flat_bar("A", 1, "10"), flat_bar("A", 2, "10", v="100")]
    result, _ = run(bars, {1: buy("A", "60", tif=TimeInForce.FOK)}, max_participation=D("0.25"))
    assert result.fills == () and result.orders[0].status is OrderStatus.CANCELLED


def test_participation_cap_splits_gtc_order_over_bars():
    bars = [flat_bar("A", i, "10", v="100") for i in range(1, 6)]
    result, _ = run(bars, {1: buy("A", "60")}, max_participation=D("0.25"))
    assert [(f.ts_ns // DAY, f.quantity) for f in result.fills] == [
        (2, D("25")),
        (3, D("25")),
        (4, D("10")),
    ]
    record = result.orders[0]
    assert record.status is OrderStatus.FILLED and record.filled_quantity == D("60")


def test_participation_budget_is_shared_between_orders_on_a_bar():
    bars = [flat_bar("A", i, "10", v="100") for i in range(1, 4)]
    actions = {1: lambda ctx: (ctx.order("A", D("20")), ctx.order("A", D("20")))}
    result, _ = run(bars, actions, max_participation=D("0.25"))
    assert [(f.ts_ns // DAY, f.quantity) for f in result.fills] == [
        (2, D("20")),
        (2, D("5")),
        (3, D("15")),
    ]


def test_orders_wait_for_symbols_without_a_bar():
    bars = [
        flat_bar("A", 1, "10"),
        flat_bar("B", 1, "10"),
        flat_bar("A", 2, "10"),
        flat_bar("A", 3, "10"),
        flat_bar("B", 3, "11"),
    ]
    actions = {1: lambda ctx: (ctx.order("B", D("5")), ctx.order("B", D("5"), tif=TimeInForce.DAY))}
    result, _ = run(bars, actions)
    gtc, day = result.orders
    assert (gtc.status, gtc.avg_price) == (OrderStatus.FILLED, D("11"))
    assert day.status is OrderStatus.EXPIRED and day.filled_quantity == 0


def test_zero_lot_orders_are_skipped_and_quantities_are_lot_rounded():
    lot10 = {"A": Instrument("A", lot_size=D("10"))}
    ids = {}

    def place(ctx: Context) -> None:
        ids["tiny"] = ctx.order("A", D("9"))
        ids["rounded"] = ctx.order("A", D("37"))

    result, _ = run(trending(), {1: place}, instruments=lot10)
    assert ids["tiny"] == 0 and ids["rounded"] > 0
    assert [f.quantity for f in result.fills] == [D("30")]


def test_cancel_and_open_orders():
    state = {}

    def place(ctx: Context) -> None:
        state["id"] = ctx.order("A", D("1"), limit=D("50"))
        state["open"] = ctx.open_orders("A")

    def cancel(ctx: Context) -> None:
        state["cancelled"] = ctx.cancel(state["id"])
        state["again"] = ctx.cancel(state["id"])
        state["after"] = ctx.open_orders()

    result, _ = run(trending(), {1: place, 2: cancel})
    assert len(state["open"]) == 1 and state["after"] == ()
    assert state["cancelled"] and not state["again"]
    assert result.orders[0].status is OrderStatus.CANCELLED


# --- risk limits ------------------------------------------------------------------


def test_leverage_limit_rejects_whole_order():
    result, _ = run(trending(), {1: buy("A", "200")}, initial_cash=D(10_000))  # ~20k > 10k equity
    assert result.fills == ()
    assert result.orders[0].status is OrderStatus.REJECTED
    assert result.orders[0].reason == "leverage limit exceeded"
    assert any("leverage limit exceeded" in w for w in result.warnings)


def test_leverage_limit_allows_full_investment_and_scales_with_config():
    full, _ = run(trending(), {1: buy("A", "99")}, initial_cash=D(10_000))
    assert len(full.fills) == 1
    levered, _ = run(trending(), {1: buy("A", "150")}, initial_cash=D(10_000), max_leverage=D(2))
    assert len(levered.fills) == 1
    assert levered.gross_exposure[-1] > levered.equity[-1]


def test_short_selling_respects_flag_and_leverage():
    allowed, _ = run(trending(), {1: sell("A", "50")})
    assert allowed.final_positions[0].quantity == D("-50")
    disabled, _ = run(trending(), {1: sell("A", "50")}, allow_short=False)
    assert disabled.fills == () and disabled.orders[0].reason == "short selling disabled"
    too_big, _ = run(trending(), {1: sell("A", "300")})
    assert too_big.orders[0].status is OrderStatus.REJECTED


def test_reducing_fills_are_never_rejected_by_leverage():
    bars = [
        flat_bar("A", 1, "100"),
        flat_bar("A", 2, "100"),
        flat_bar("A", 3, "40"),
        flat_bar("A", 4, "40"),
    ]
    actions = {1: buy("A", "99"), 2: sell("A", "99")}
    result, _ = run(bars, actions)
    assert [o.status for o in result.orders] == [OrderStatus.FILLED, OrderStatus.FILLED]


def test_rebalance_sells_before_buys_so_proceeds_fund_purchases():
    bars = [flat_bar(s, d, "100") for s in "AB" for d in range(1, 5)]
    actions = {
        1: lambda ctx: ctx.rebalance({"A": 0.95}),
        3: lambda ctx: ctx.rebalance({"B": 0.95}),
    }
    result, _ = run(bars, actions)
    assert all(o.status is OrderStatus.FILLED for o in result.orders)
    assert [p.symbol for p in result.final_positions] == ["B"]
    assert result.warnings == ()


def test_commissions_and_slippage_reach_the_ledger():
    cost = CompositeCost(BpsCommission(D(10)), SellTax(D(5)))
    bars = [flat_bar("A", d, "100") for d in range(1, 5)]
    actions = {1: buy("A", "10"), 2: sell("A", "10")}
    result, _ = run(bars, actions, cost=cost, slippage=FixedBpsSlippage(D(100)))
    buy_fill, sell_fill = result.fills
    # 1% slippage is clamped to the flat bar's range, so prices stay at 100
    assert buy_fill.price == D("100") and buy_fill.fee == D("1")
    assert sell_fill.fee == D("1.5")
    assert result.equity[-1] == D("10000") - D("2.5")


# --- execution models ----------------------------------------------------------------


def test_cost_models():
    inst = Instrument("A", multiplier=D(10))
    assert BpsCommission(D(10)).fee(inst, Side.BUY, D(5), D(20)) == D("1")
    assert BpsCommission(D(10), D(3)).fee(inst, Side.BUY, D(5), D(20)) == D("3")
    assert PerUnitCommission(D("0.005"), D("1")).fee(inst, Side.SELL, D(100), D(20)) == D("1")
    assert PerUnitCommission(D("0.02")).fee(inst, Side.SELL, D(100), D(20)) == D("2")
    assert SellTax(D(10)).fee(inst, Side.BUY, D(5), D(20)) == 0
    assert SellTax(D(10)).fee(inst, Side.SELL, D(5), D(20)) == D("1")
    both = CompositeCost(BpsCommission(D(10)), SellTax(D(10)))
    assert both.fee(inst, Side.SELL, D(5), D(20)) == D("2")
    with pytest.raises(ValueError):
        BpsCommission(D(-1))


def test_slippage_is_adverse_tick_aligned_and_inside_the_bar():
    inst = Instrument("A")
    wide = bar("A", 1, "100", "110", "90", "100")
    fixed = FixedBpsSlippage(D(10))
    assert fixed.adjust(inst, Side.BUY, D(1), D("100"), wide) == D("100.10")
    assert fixed.adjust(inst, Side.SELL, D(1), D("100"), wide) == D("99.90")
    assert FixedBpsSlippage(D(10_000)).adjust(inst, Side.BUY, D(1), D("100"), wide) == D("110")
    assert NoSlippage().adjust(inst, Side.BUY, D(1), D("100.004"), wide) == D("100.01")

    impact = SquareRootImpact(D("0.5"))
    small = impact.adjust(inst, Side.BUY, D(10), D("100"), wide)
    large = impact.adjust(inst, Side.BUY, D(400), D("100"), wide)
    assert D("100") < small < large <= wide.high


def test_execution_model_validates_and_handles_zero_volume():
    inst = Instrument("A")
    with pytest.raises(ValueError):
        BarExecutionModel(max_participation=D(0))
    model = BarExecutionModel(max_participation=D("0.5"))
    empty = bar("A", 1, "10", "10", "10", "10", v="0")
    from vietquant.core.domain import Order

    order = Order(1, "A", Side.BUY, D(5), ts_ns=0)
    assert model.execute(order, D(5), empty, inst) is None
    with pytest.raises(ValueError):
        model.execute(order, D(0), empty, inst)


# --- strategies and determinism ---------------------------------------------------------


def test_every_builtin_trades_on_a_synthetic_universe():
    instruments, bars = synthetic(periods=400, symbols=6)
    data = MarketData.from_bars(bars)
    config = BacktestConfig(initial_cash=D(1_000_000))
    strategies = {
        "buy_and_hold": BuyAndHold(),
        "sma_crossover": SmaCrossover(10, 40),
        "xs_momentum": CrossSectionalMomentum(
            lookback=60, skip=5, top=2, bottom=2, rebalance_every=10
        ),
        "zscore_reversion": ZScoreMeanReversion(window=20, entry=1.5, exit=0.5),
        "inverse_volatility": InverseVolatility(window=30, rebalance_every=10),
    }
    assert set(strategies) == set(STRATEGIES)
    for name, strategy in strategies.items():
        result = run_backtest(data, instruments, strategy, config)
        assert result.fills, name
        assert result.strategy_name == name
        assert len(result.equity) == len(data.timeline)
        assert all(e > 0 for e in result.equity), name
        assert not any("rejected" in w for w in result.warnings), (name, result.warnings)


def test_momentum_goes_long_winners_and_short_losers():
    bars = []
    for day in range(1, 8):
        for name, drift in (("UP", 1.05), ("MID", 1.0), ("DN", 0.95)):
            bars.append(flat_bar(name, day, f"{100 * drift**day:.2f}"))
    data = MarketData.from_bars(bars)
    strategy = CrossSectionalMomentum(lookback=3, skip=0, top=1, bottom=1, rebalance_every=100)
    result = run_backtest(
        data, {s: Instrument(s) for s in data.symbols}, strategy, BacktestConfig()
    )
    holdings = {p.symbol: p.quantity for p in result.final_positions}
    assert holdings["UP"] > 0 and holdings["DN"] < 0 and "MID" not in holdings


def test_sma_crossover_enters_on_uptrend_and_exits_on_downtrend():
    closes = [str(100 + i) for i in range(30)] + [str(130 - 3 * i) for i in range(1, 30)]
    bars = [flat_bar("A", i + 1, c) for i, c in enumerate(closes)]
    data = MarketData.from_bars(bars)
    result = run_backtest(data, {"A": Instrument("A")}, SmaCrossover(3, 10), BacktestConfig())
    sides = [f.side for f in result.fills]
    assert sides[0] is Side.BUY and Side.SELL in sides
    assert result.final_positions == ()


def test_backtests_are_deterministic_and_json_safe():
    instruments, bars = synthetic(periods=120)

    def once():
        strategy = build_strategy(
            "xs_momentum", {"lookback": 30, "skip": 3, "top": 2, "rebalance_every": 5}
        )
        config = BacktestConfig(initial_cash=D(500_000), cost=BpsCommission(D(3)))
        return run_backtest(MarketData.from_bars(bars), instruments, strategy, config).to_dict()

    first = once()
    assert once() == first
    encoded = json.dumps(first)
    assert json.loads(encoded)["strategy_params"]["top"] == 2
    assert isinstance(first["equity"][0], str) and first["fills"]


def test_recorded_values_are_collected_per_timestamp():
    result, _ = run(
        trending(), {i: (lambda ctx: ctx.record(x=float(ctx.ts_ns // DAY))) for i in (1, 3)}
    )
    assert result.records == {"x": ((DAY, 1.0), (3 * DAY, 3.0))}
    with pytest.raises(ValueError):
        run(trending(), {1: lambda ctx: ctx.record(x=float("nan"))})


def test_build_strategy_validates_names_and_parameters():
    assert build_strategy("sma_crossover", {"fast": 3, "slow": 9}).params["slow"] == 9
    with pytest.raises(ValueError):
        build_strategy("nope", {})
    with pytest.raises(ValueError):
        build_strategy("sma_crossover", {"bogus": 1})
    for name, params in [
        ("sma_crossover", {"fast": 10, "slow": 5}),
        ("xs_momentum", {"lookback": 10, "skip": 10}),
        ("zscore_reversion", {"entry": 0.5, "exit": 1.0}),
        ("inverse_volatility", {"window": 1}),
        ("buy_and_hold", {"weights": {"A": -1.0}}),
    ]:
        with pytest.raises(ValueError):
            build_strategy(name, params)


def test_run_backtest_rejects_missing_instruments_and_bad_config():
    data = MarketData.from_bars(trending())
    with pytest.raises(ValueError):
        run_backtest(data, {}, Scripted({}), BacktestConfig())
    with pytest.raises(ValueError):
        BacktestConfig(initial_cash=D(0))
    with pytest.raises(ValueError):
        BacktestConfig(max_leverage=D(0))


# --- review regressions ------------------------------------------------------------


class _OneCancelsOther(Strategy):
    """Submits two market orders; the first fill cancels the second (OCO-style)."""

    name = "oco"

    def __init__(self) -> None:
        super().__init__()
        self.ids: list[int] = []

    def on_start(self, ctx: Context) -> None:
        self.ids = [ctx.order("A", D(1)), ctx.order("A", D(1))]

    def on_bar(self, ctx: Context) -> None:
        pass

    def on_fill(self, ctx: Context, fill) -> None:
        if fill.order_id == self.ids[0]:
            assert ctx.cancel(self.ids[1])


def test_cancel_from_on_fill_skips_the_cancelled_order():
    data = MarketData.from_bars(trending())
    result = run_backtest(
        data, {"A": Instrument("A")}, _OneCancelsOther(), BacktestConfig(initial_cash=D(10_000))
    )
    statuses = [(r.order.id, r.status, r.filled_quantity) for r in result.orders]
    assert statuses == [(1, OrderStatus.FILLED, D(1)), (2, OrderStatus.CANCELLED, D(0))]
    assert len(result.fills) == 1 and result.final_positions[0].quantity == D(1)


def test_equity_exhaustion_halts_the_run_and_cancels_orders():
    closes = ("100", "100", "300", "600", "900")
    bars = [flat_bar("A", i + 1, c) for i, c in enumerate(closes)]
    result, _ = run(
        bars,
        {1: sell("A", "95"), 2: buy("A", "1", limit=D("1"))},
        max_leverage=D(1),
    )
    assert result.equity[-1] <= 0 and len(result.timestamps) == len(result.equity) == 3
    assert any("equity exhausted" in warning for warning in result.warnings)
    resting = result.orders[-1]
    assert resting.status is OrderStatus.CANCELLED and resting.reason == "account equity exhausted"
