"""Schedule execution algos, TCA, Gârleanu-Pedersen dynamic trading and evidence-aware sizing.

Oracles are worked by hand or come from an independent computation (the executed child orders
against the analytic schedules, the expected discounted payoff of the Gârleanu-Pedersen policy
against its perturbations, the Perold identity on a small order)."""

from __future__ import annotations

import math
import random
import statistics
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal as D
from statistics import NormalDist
from types import SimpleNamespace

import pytest

from vietquant.analytics import haircut_sharpe
from vietquant.backtest.algos import AlgoStrategy, ParentOrder, ScheduleAlgo
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.nested import _algo_spec, algo_from_spec
from vietquant.backtest.pipeline import State, build_transforms
from vietquant.backtest.sizers import sizer_from_spec
from vietquant.backtest.strategy import Context, Strategy
from vietquant.core.domain import NS_PER_DAY, Bar, Fill, Instrument, Side, to_ns
from vietquant.data.bars import MarketData
from vietquant.fund.sizing import (
    DrawdownCushion,
    EvidenceKelly,
    gz_cushion_scale,
    gz_risky_allocation,
    kelly_drawdown_probability,
    kelly_fraction_for_drawdown_probability,
    kelly_fraction_from_evidence,
    kelly_fraction_from_returns,
)
from vietquant.optimal.execution import (
    almgren_chriss,
    exponential_kernel,
    gss_optimal_strategy,
    ow_discrete_schedule,
    power_law_kernel,
)
from vietquant.optimal.impact import fit_square_root_impact, sqrt_impact
from vietquant.optimal.tca import (
    TcaFill,
    average_price,
    benchmark_costs,
    cost_curve,
    implementation_shortfall,
    interval_twap,
    interval_vwap,
    max_size_for_cost,
    pre_trade_cost,
    summarize_costs,
    tca_fills,
)
from vietquant.portfolio.dynamic import (
    GPTrader,
    gp_aim_portfolio,
    gp_policy,
    gp_trade_rate,
    partial_adjust,
)
from vietquant.runtime.executors import AlgoExecutor, algo_from_config
from vietquant.runtime.kernel import Runtime
from vietquant.runtime.replay import bar_events
from vietquant.runtime.rules import rules_from_instrument
from vietquant.runtime.strategy import Strategy as RuntimeStrategy
from vietquant.runtime.venues.sim import SimulatedVenue

LOT = 100

# ---------------------------------------------------------------------------------------
# ScheduleAlgo
# ---------------------------------------------------------------------------------------

AC = {
    "model": "ac",
    "horizon": 5.0,
    "slices": 5,
    "sigma": 0.95,
    "eta": 2.5e-6,
    "gamma": 2.5e-7,
    "risk_aversion": 2e-6,
}
OW = {"model": "ow", "horizon": 4.0, "slices": 5, "rho": 0.5}
GSS_EXP = {"model": "gss", "horizon": 4.0, "slices": 5, "kernel": "exponential", "rho": 0.5}
GSS_POW = {"model": "gss", "horizon": 4.0, "slices": 6, "kernel": "power_law", "beta": 0.4}


def analytic(spec: dict, shares: float) -> list[float]:
    """The schedule from :mod:`vietquant.optimal.execution`, computed without the algo."""
    n = spec["slices"]
    if spec["model"] == "ac":
        sol = almgren_chriss(
            shares,
            n,
            spec["horizon"],
            spec["sigma"],
            spec["eta"],
            spec["gamma"],
            spec["risk_aversion"],
        )
        return sol.trades
    if spec["model"] == "ow":
        return ow_discrete_schedule(shares, n - 1, spec["horizon"], spec["rho"])
    times = [spec["horizon"] * i / (n - 1) for i in range(n)]
    kernel = (
        exponential_kernel(1.0, spec["rho"])
        if spec["kernel"] == "exponential"
        else power_law_kernel(1.0, spec["beta"])
    )
    return gss_optimal_strategy(times, kernel, shares).trades


def flat_bars(count: int, price: int = 100, volume: int = 10**9) -> list[Bar]:
    p = D(price)
    return [Bar("A", (i + 1) * NS_PER_DAY, p, p, p, p, D(volume)) for i in range(count)]


class Parent(Strategy):
    name = "parent"

    def __init__(self, quantity: int, at: int = 1) -> None:
        super().__init__()
        self.quantity, self.at = quantity, at
        self.parent_id = None

    def on_bar(self, ctx: Context) -> None:
        if ctx.ts_ns // NS_PER_DAY == self.at and self.parent_id is None:
            self.parent_id = ctx.order("A", D(self.quantity))


def run_schedule(algo, quantity: int, bars: int = 14, **config):
    algo_strategy = AlgoStrategy(Parent(quantity), algo)
    config.setdefault("initial_cash", D(100_000_000))
    result = run_backtest(
        MarketData.from_bars(flat_bars(bars)),
        {"A": Instrument("A", lot_size=D(LOT))},
        algo_strategy,
        BacktestConfig(**config),
    )
    return result, algo_strategy


@pytest.mark.parametrize("spec", [AC, OW, GSS_EXP, GSS_POW], ids=["ac", "ow", "gss-exp", "gss-pow"])
def test_executed_schedule_matches_the_analytic_one_without_noise(spec: dict) -> None:
    quantity = 30_000
    algo = ScheduleAlgo(**spec)
    result, wrapper = run_schedule(algo, quantity)
    executed = {f.ts_ns // NS_PER_DAY: f.quantity for f in result.fills}
    want = analytic(spec, quantity)
    n = spec["slices"]
    # the parent arrives on bar 1, slice j is sent there + j and trades on the next bar
    got = [executed.get(2 + j, D(0)) for j in range(n)]
    assert [int(q) // LOT for q in got] == algo.plan(quantity // LOT)
    assert sum(got) == quantity and all(q % LOT == 0 for q in got)
    for j in range(n):  # within one lot of the analytic trade, and of its cumulative sum
        assert abs(float(got[j]) - want[j]) < LOT
        assert abs(float(sum(got[: j + 1])) - sum(want[: j + 1])) < LOT
    (report,) = wrapper.reports()
    assert report.status == "done" and report.filled == quantity


def test_ac_zero_risk_aversion_is_twap_and_risk_aversion_front_loads() -> None:
    flat = ScheduleAlgo(**{**AC, "risk_aversion": 0.0}).weights()
    assert flat == pytest.approx([0.2] * 5)
    front = ScheduleAlgo(**AC).weights()
    assert all(a > b for a, b in zip(front, front[1:], strict=False))
    assert sum(front) == pytest.approx(1.0)
    # sinh path: x_j = X sinh(kappa (T - t_j)) / sinh(kappa T), kappa from cosh(kappa tau)
    sol = almgren_chriss(1.0, 5, 5.0, 0.95, 2.5e-6, 2.5e-7, 2e-6)
    assert front == pytest.approx(sol.trades)


def test_ow_blocks_at_both_ends_and_gss_exponential_is_ow() -> None:
    w = ScheduleAlgo(**OW).weights()
    assert w[0] == pytest.approx(w[-1]) and w[0] > 2 * w[1]
    assert w[1] == pytest.approx(w[2]) == pytest.approx(w[3])
    assert ScheduleAlgo(**GSS_EXP).weights() == pytest.approx(w)


@pytest.mark.parametrize("spec", [AC, OW, GSS_POW])
@pytest.mark.parametrize("lots", [1, 7, 37, 1000])
def test_plan_conserves_lots_and_stays_within_one_lot_of_the_analytic_weights(spec, lots) -> None:
    algo = ScheduleAlgo(**spec)
    plan = algo.plan(lots)
    assert sum(plan) == lots and len(plan) == spec["slices"]
    assert all(abs(p - w * lots) < 1.0 for p, w in zip(plan, algo.weights(), strict=True))
    assert algo.plan(0) == [0] * spec["slices"]


def test_slices_carry_forward_under_a_participation_cap() -> None:
    # 10% of 10,000 = 1,000 shares per bar: the front-loaded first slice (57%) spills over
    algo = ScheduleAlgo(**AC)
    algo_strategy = AlgoStrategy(Parent(5000), algo)
    bars = flat_bars(14, volume=10_000)
    result = run_backtest(
        MarketData.from_bars(bars),
        {"A": Instrument("A", lot_size=D(LOT))},
        algo_strategy,
        BacktestConfig(initial_cash=D(100_000_000), max_participation=D("0.1")),
    )
    per_bar = [f.quantity for f in result.fills]
    assert per_bar[0] == 1000 and sum(per_bar) == 5000
    assert algo_strategy.reports()[0].status == "done"


@pytest.mark.parametrize(
    "bad,match",
    [
        ({"model": "nope", "horizon": 1.0}, "model must be one of"),
        ({"model": "ow", "horizon": 1.0}, "needs rho"),
        ({"model": "ow", "horizon": 1.0, "rho": 1.0, "sigma": 2.0}, "do not belong to model"),
        ({"model": "ac", "horizon": 1.0, "sigma": 1.0}, "needs eta"),
        ({"model": "ac", "horizon": 1.0, "sigma": 1.0, "eta": 1.0, "kernel": "linear"}, "gss"),
        ({"model": "gss", "horizon": 1.0, "kernel": "exponential"}, "needs rho"),
        ({"model": "gss", "horizon": 1.0, "kernel": "bogus"}, "kernel must be one of"),
        ({"model": "ow", "horizon": 1.0, "rho": 1.0, "slices": 1}, "slices must be >= 2"),
        ({"model": "ow", "horizon": 0.0, "rho": 1.0}, "horizon"),
        ({"model": "ow", "horizon": 1.0, "rho": 1.0, "limit_ticks": 2}, "limit_ticks"),
        ({"model": "ow", "horizon": 1.0, "rho": 1.0, "child_type": "iceberg"}, "child_type"),
        # eta must exceed gamma tau / 2 (Almgren-Chriss eta~ > 0): the model's own check
        (
            {"model": "ac", "horizon": 5.0, "sigma": 1.0, "eta": 1e-9, "gamma": 1e-3},
            "eta must exceed",
        ),
    ],
)
def test_schedule_algo_rejects_bad_parameters(bad: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        ScheduleAlgo(**bad)


def _limit_view(close: str, band: tuple[str, str] | None, tick: str = "0.05"):
    bar = Bar("A", NS_PER_DAY, D(close), D(close), D(close), D(close), D(10**6))
    return SimpleNamespace(
        k=0,
        bar=bar,
        instrument=Instrument("A", tick_size=D(tick), lot_size=D(LOT)),
        open_quantity=D(0),
        band=lambda: None if band is None else (D(band[0]), D(band[1])),
    )


def _parent(side: Side, algo: ScheduleAlgo, limit: str | None = None) -> ParentOrder:
    return ParentOrder(
        -1, "A", side, D(1000), None if limit is None else D(limit), "", algo, 0, D(100)
    )


def test_limit_children_are_clipped_into_the_band_and_snapped_to_the_tick() -> None:
    algo = ScheduleAlgo(**{**OW, "child_type": "limit", "limit_ticks": 3})
    # buy: last close 100 moved 3 ticks through the market
    (child,) = algo.children(_parent(Side.BUY, algo), _limit_view("100", ("93", "107")))
    assert child.kind == "limit" and child.limit == D("100.15")
    (child,) = algo.children(_parent(Side.SELL, algo), _limit_view("100", ("93", "107")))
    assert child.limit == D("99.85")
    # a price beyond the band is clipped to its edge
    far = ScheduleAlgo(**{**OW, "child_type": "limit", "limit_ticks": 1000})
    (child,) = far.children(_parent(Side.BUY, far), _limit_view("100", ("93", "107")))
    assert child.limit == D("107")
    (child,) = far.children(_parent(Side.SELL, far), _limit_view("100", ("93", "107")))
    assert child.limit == D("93")
    # the parent's own limit wins, is clipped into the band and snapped passively
    own = ScheduleAlgo(**{**OW, "child_type": "limit"})
    (child,) = own.children(_parent(Side.BUY, own, "101.234"), _limit_view("100", ("93", "107")))
    assert child.limit == D("101.20")
    (child,) = own.children(_parent(Side.SELL, own, "101.234"), _limit_view("100", ("93", "107")))
    assert child.limit == D("101.25")
    (child,) = own.children(_parent(Side.BUY, own, "50"), _limit_view("100", ("93", "107")))
    assert child.limit == D("93")
    # without a band the price is only snapped
    (child,) = algo.children(_parent(Side.BUY, algo), _limit_view("100", None))
    assert child.limit == D("100.15")


def test_algos_are_selected_by_name_in_the_bar_engine_and_the_runtime() -> None:
    spec = {"name": "schedule", **GSS_POW, "child_type": "limit", "limit_ticks": 2}
    algo = algo_from_spec(spec)
    assert isinstance(algo, ScheduleAlgo) and algo.kernel == "power_law"
    assert algo_from_spec(_algo_spec(algo)) == algo  # the JSON description round-trips
    with pytest.raises(ValueError, match="invalid parameters for algo schedule"):
        algo_from_spec({"name": "schedule"})  # model and horizon are required
    with pytest.raises(ValueError, match="schedule"):
        algo_from_spec("nope")
    config = {"type": "schedule", **GSS_POW, "child_type": "limit", "limit_ticks": 2}
    assert algo_from_config(config) == algo
    with pytest.raises(ValueError, match=r"unknown keys \['bogus'\]"):
        algo_from_config({"type": "schedule", **OW, "bogus": 1})
    with pytest.raises(ValueError, match="needs rho"):
        algo_from_config({"type": "schedule", "model": "ow", "horizon": 3})


START = date(2026, 1, 5)
ID = "SIM:AAA"
INSTR = Instrument("AAA", tick_size=D("0.01"), lot_size=D(100))


def _day_ns(i: int) -> int:
    return to_ns(datetime.combine(START + timedelta(days=i), time(0), tzinfo=UTC))


def _wavy() -> MarketData:
    volumes = [900, 1100, 1000, 2000, 3000, 1000, 500, 4000, 2500, 1500, 3500, 800, 2200, 1800]
    closes = [100, 101, 100, 102, 103, 101, 100, 104, 105, 103, 106, 104, 103, 105]
    bars, prev = [], closes[0]
    for i, (c, v) in enumerate(zip(closes, volumes, strict=True)):
        bars.append(
            Bar(
                "AAA",
                _day_ns(i),
                D(prev),
                D(max(prev, c) + 1),
                D(min(prev, c) - 1),
                D(c),
                D(v * 100),
            )
        )
        prev = c
    return MarketData.from_bars(bars)


class _Trigger(Strategy):
    name = "trigger"

    def __init__(self, quantity: int, at: int = 3) -> None:
        super().__init__(quantity=quantity)
        self.quantity, self.at, self.i = quantity, at, -1

    def on_start(self, ctx: Context) -> None:
        self.i = -1

    def on_bar(self, ctx: Context) -> None:
        self.i += 1
        if self.i == self.at:
            ctx.order("AAA", D(self.quantity))


class _RuntimeTrigger(RuntimeStrategy):
    name = "trigger"

    def __init__(self, executor: AlgoExecutor, quantity: int, at: int = 3) -> None:
        super().__init__("trigger", [ID])
        self.executor, self.quantity, self.at, self.i = executor, quantity, at, -1

    def on_bar(self, event) -> None:
        self.i += 1
        if self.i == self.at:
            self.executor.execute(ID, "buy", self.quantity)


@pytest.mark.parametrize("spec", [AC, OW, GSS_POW], ids=["ac", "ow", "gss"])
def test_runtime_executor_follows_the_bar_engine_schedule(spec: dict) -> None:
    data = _wavy()
    algo = ScheduleAlgo(**spec)
    result = run_backtest(
        data,
        {"AAA": INSTR},
        AlgoStrategy(_Trigger(6000), algo),
        BacktestConfig(initial_cash=D(10**9)),
    )
    rules = {ID: rules_from_instrument("SIM", INSTR, currency="USD")}
    rt = Runtime(rules=rules, venue=SimulatedVenue(rules.__getitem__), initial_cash=D(10**9))
    executor = AlgoExecutor(None, [ID], algo={"type": "schedule", **spec})
    rt.add_strategy(executor)
    rt.add_strategy(_RuntimeTrigger(executor, 6000))
    rt.run(bar_events(data))
    engine = [(f.side.value, f.quantity, f.price, f.ts_ns) for f in result.fills]
    runtime = [(f.side.value, f.quantity, f.price, f.ts_init) for f in rt.cache.fills()]
    assert len(engine) >= 4 and runtime == engine
    assert sum(q for _, q, _, _ in runtime) == 6000


# ---------------------------------------------------------------------------------------
# TCA
# ---------------------------------------------------------------------------------------


def test_implementation_shortfall_decomposition_by_hand() -> None:
    # buy 1000 decided at 100, arrives at 100.5; 600 @ 101 (mid 100.8), 300 @ 101.4 (mid 101.2),
    # fees 5; 100 unfilled valued at the end price 102
    fills = [TcaFill(600, 101.0, 100.8, 3.0), TcaFill(300, 101.4, 101.2, 2.0)]
    r = implementation_shortfall("buy", 1000, 100.0, fills, arrival_price=100.5, end_price=102.0)
    assert r.delay == pytest.approx(450.0)  # 900 * 0.5
    assert r.trading == pytest.approx(570.0)  # 600 * 0.5 + 300 * 0.9
    assert r.timing == pytest.approx(390.0)  # 600 * 0.3 + 300 * 0.7
    assert r.impact == pytest.approx(180.0)  # 900 * 0.2
    assert r.opportunity == pytest.approx(200.0)  # 100 * 2
    assert r.fees == pytest.approx(5.0)
    assert r.total == pytest.approx(1225.0)
    # Perold: sum q (p - Pd) + (X - q)(PT - Pd) + fees
    assert r.total == pytest.approx(600 * 1.0 + 300 * 1.4 + 100 * 2.0 + 5.0)
    assert r.delay + r.timing + r.impact + r.opportunity + r.fees == pytest.approx(r.total)
    assert r.bps("total") == pytest.approx(1225.0 / 100_000.0 * 10_000)
    assert r.fill_rate == pytest.approx(0.9) and r.avg_price == pytest.approx(
        (600 * 101 + 300 * 101.4) / 900
    )
    assert r.as_dict()["impact_bps"] == pytest.approx(180.0 / 100_000.0 * 10_000)


def test_sell_side_mirrors_the_buy_side() -> None:
    fills = [TcaFill(500, 99.0, 99.2, 0.0)]
    r = implementation_shortfall("sell", 500, 100.0, fills, arrival_price=99.8)
    assert r.delay == pytest.approx(500 * 0.2)  # sold into a lower price: a cost
    assert r.trading == pytest.approx(500 * 0.8)
    assert r.timing == pytest.approx(500 * 0.6) and r.impact == pytest.approx(500 * 0.2)
    assert r.opportunity == 0.0 and r.total == pytest.approx(500 * 1.0)  # (100 - 99) * 500


def test_decomposition_without_market_prices_has_no_timing_or_impact() -> None:
    r = implementation_shortfall("buy", 100, 10.0, [TcaFill(100, 10.5)], arrival_price=10.2)
    assert r.timing is None and r.impact is None and r.bps("impact") is None
    assert r.trading == pytest.approx(30.0) and r.delay == pytest.approx(20.0)
    assert r.total == pytest.approx(50.0)  # no unfilled part: no end price needed


def test_shortfall_rejects_inconsistent_orders() -> None:
    with pytest.raises(ValueError, match="end_price is required"):
        implementation_shortfall("buy", 100, 10.0, [TcaFill(50, 10.0)])
    with pytest.raises(ValueError, match="exceed the order"):
        implementation_shortfall("buy", 100, 10.0, [TcaFill(150, 10.0)])
    with pytest.raises(ValueError, match="side"):
        implementation_shortfall("hold", 100, 10.0, [TcaFill(100, 10.0)])
    with pytest.raises(ValueError, match="quantity"):
        TcaFill(0, 10.0)
    # nothing filled: the whole order is opportunity cost
    r = implementation_shortfall("buy", 100, 10.0, [], end_price=10.5)
    assert r.avg_price is None and r.opportunity == pytest.approx(50.0) and r.fill_rate == 0.0


def test_tca_fills_from_engine_fills() -> None:
    fills = [
        Fill(1, "A", Side.BUY, D(100), D("10.1"), 1, D("0.5")),
        Fill(1, "A", Side.BUY, D(300), D("10.3"), 2, D("1.5")),
    ]
    rows = tca_fills(fills, mids=[10.0, None])
    assert rows == [TcaFill(100.0, 10.1, 10.0, 0.5), TcaFill(300.0, 10.3, None, 1.5)]
    assert average_price(rows) == pytest.approx((100 * 10.1 + 300 * 10.3) / 400)
    with pytest.raises(ValueError, match="one entry per fill"):
        tca_fills(fills, mids=[10.0])


def test_benchmarks_by_hand() -> None:
    prices, volumes = [100.0, 101.0, 102.0], [100.0, 200.0, 300.0]
    assert interval_vwap(prices, volumes) == pytest.approx(60_800 / 600)
    assert interval_twap(prices) == pytest.approx(101.0)
    b = benchmark_costs(
        "buy", 101.5, arrival_price=100.0, interval_prices=prices, interval_volumes=volumes,
        close_price=102.0,
    )  # fmt: skip
    assert b.arrival_bps == pytest.approx(150.0)
    assert b.vwap_bps == pytest.approx((101.5 - 60_800 / 600) / (60_800 / 600) * 10_000)
    assert b.twap_bps == pytest.approx(0.5 / 101.0 * 10_000)
    assert b.close_bps == pytest.approx(-0.5 / 102.0 * 10_000)  # bought below the close
    sell = benchmark_costs(
        "sell", 101.5, arrival_price=100.0, interval_prices=prices, interval_volumes=volumes
    )
    assert sell.arrival_bps == pytest.approx(-150.0) and sell.close_bps is None
    with pytest.raises(ValueError, match="no volume"):
        interval_vwap([1.0], [0.0])


def test_summarize_costs_weights_by_notional() -> None:
    a = implementation_shortfall("buy", 1000, 100.0, [TcaFill(1000, 100.1, 100.1)])  # 100
    b = implementation_shortfall("buy", 100, 10.0, [TcaFill(100, 10.2, 10.2)])  # 20 on 1,000
    s = summarize_costs([a, b, a], ["twap", "vwap", "twap"])
    assert list(s) == ["twap", "vwap"] and s["twap"].orders == 2
    assert s["twap"].total_bps == pytest.approx(10.0) and s["vwap"].total_bps == pytest.approx(
        200.0
    )
    assert s["twap"].notional == pytest.approx(200_000.0)
    assert s["twap"].impact_bps == pytest.approx(0.0)
    mixed = summarize_costs(
        [a, implementation_shortfall("buy", 10, 10.0, [TcaFill(10, 10.1)])], ["x", "x"]
    )
    assert mixed["x"].impact_bps is None and mixed["x"].trading_bps is not None
    with pytest.raises(ValueError, match="one entry per result"):
        summarize_costs([a], [])


def test_pre_trade_cost_follows_the_square_root_law() -> None:
    q, v, sigma = 100_000.0, 1_000_000.0, 0.02
    e = pre_trade_cost(q, 50.0, v, sigma, half_spread_bps=5.0, fee_bps=2.0, horizon_days=1.0)
    terminal = sqrt_impact(q, v, sigma) * 1e4  # Y sigma sqrt(Q / V) = 63.25 bps
    assert terminal == pytest.approx(0.02 * math.sqrt(0.1) * 1e4)
    assert e.terminal_impact_bps == pytest.approx(terminal)
    assert e.impact_cost_bps == pytest.approx(2.0 / 3.0 * terminal)  # int sqrt(u) du = 2/3
    assert e.expected_cost_bps == pytest.approx(2.0 / 3.0 * terminal + 7.0)
    assert e.expected_cost == pytest.approx(e.expected_cost_bps / 1e4 * q * 50.0)
    assert e.participation == pytest.approx(0.1)
    assert e.timing_risk_bps == pytest.approx(0.02 * math.sqrt(1.0 / 3.0) * 1e4)
    assert (
        e.impact_cost_low_bps is None and pre_trade_cost(q, 50.0, v, sigma).timing_risk_bps is None
    )
    # the cost per share grows like sqrt(Q): four times the size doubles the impact
    curve = cost_curve([25_000.0, 100_000.0], 50.0, v, sigma)
    assert curve[1].impact_cost_bps == pytest.approx(2 * curve[0].impact_cost_bps)


def test_pre_trade_cost_uses_a_fit_and_reports_the_scatter() -> None:
    rng = random.Random(3)
    sizes = [rng.uniform(1e4, 3e5) for _ in range(200)]
    vols = [1e6] * 200
    sig = [0.02] * 200
    impacts = [0.8 * 0.02 * math.sqrt(q / 1e6) * math.exp(rng.gauss(0, 0.3)) for q in sizes]
    fit = fit_square_root_impact(sizes, vols, sig, impacts, fixed_delta=0.5)
    assert fit.y == pytest.approx(0.8, rel=0.1) and fit.delta == 0.5
    e = pre_trade_cost(100_000.0, 50.0, 1e6, 0.02, fit=fit)
    assert e.terminal_impact_bps == pytest.approx(
        sqrt_impact(1e5, 1e6, 0.02, fit.y, fit.delta) * 1e4
    )
    scatter = math.exp(fit.residual_std)
    assert e.impact_cost_low_bps == pytest.approx(e.impact_cost_bps / scatter)
    assert e.impact_cost_high_bps == pytest.approx(e.impact_cost_bps * scatter)
    assert scatter == pytest.approx(math.exp(0.3), rel=0.15)
    with pytest.raises(ValueError, match="not both"):
        pre_trade_cost(1.0, 1.0, 1e6, 0.02, y=1.0, fit=fit)


def test_max_size_for_cost_inverts_the_estimate() -> None:
    v, sigma = 2e6, 0.015
    q = max_size_for_cost(40.0, v, sigma, half_spread_bps=4.0, fee_bps=1.0)
    assert pre_trade_cost(
        q, 20.0, v, sigma, half_spread_bps=4.0, fee_bps=1.0
    ).expected_cost_bps == (pytest.approx(40.0))
    assert q < v  # a 35 bps impact budget is a fraction of the day's volume
    with pytest.raises(ValueError, match="does not cover"):
        max_size_for_cost(5.0, v, sigma, half_spread_bps=5.0)
    with pytest.raises(ValueError, match="must be positive"):
        max_size_for_cost(40.0, v, 0.0)


# ---------------------------------------------------------------------------------------
# Gârleanu-Pedersen
# ---------------------------------------------------------------------------------------

COV = [[0.04, 0.01], [0.01, 0.09]]
LOAD = [[0.02, 0.01], [0.015, 0.03]]
DECAY = [0.05, 0.5]


def test_trade_rate_solves_the_papers_quadratic_and_has_the_right_limits() -> None:
    gamma, lam, rho = 2.0, 5.0, 0.02
    rate = gp_trade_rate(gamma, lam, rho)
    a = rate * lam
    beta = 1 - rho
    assert beta * a * a + (lam * rho + gamma * beta) * a - lam * gamma * beta == pytest.approx(
        0, abs=1e-12
    )
    assert 0 < rate < 1
    assert gp_trade_rate(gamma, 1e-9, rho) == pytest.approx(1.0, abs=1e-6)  # free trading: at once
    rates = [gp_trade_rate(gamma, lam, rho) for lam in (0.5, 5.0, 50.0, 500.0)]
    assert rates == sorted(rates, reverse=True)  # costlier trading is slower
    assert gp_trade_rate(4.0, 5.0, rho) > rate  # a more risk-averse investor trades faster
    with pytest.raises(ValueError, match="rho"):
        gp_trade_rate(1.0, 1.0, 1.0)


def test_proportional_cost_gives_a_scalar_rate_in_every_direction() -> None:
    p = gp_policy(COV, LOAD, DECAY, risk_aversion=2.0, cost=5.0, rho=0.02)
    rate = gp_trade_rate(2.0, 5.0, 0.02)
    assert p.rate[0][0] == pytest.approx(rate) and p.rate[1][1] == pytest.approx(rate)
    assert abs(p.rate[0][1]) < 1e-12 and abs(p.rate[1][0]) < 1e-12
    # the same answer when Lambda = lambda Sigma is passed as a matrix (eigen route)
    full = gp_policy(
        COV, LOAD, DECAY, risk_aversion=2.0, cost=[[5.0 * x for x in row] for row in COV], rho=0.02
    )
    for a, b in zip(sum(p.rate, []), sum(full.rate, []), strict=True):
        assert a == pytest.approx(b, abs=1e-10)
    for a, b in zip(sum(p.aim_loadings, []), sum(full.aim_loadings, []), strict=True):
        assert a == pytest.approx(b, abs=1e-10)
    # the curvature A = a Sigma, a = lambda * rate
    for i in range(2):
        for j in range(2):
            assert full.curvature[i][j] == pytest.approx(5.0 * rate * COV[i][j], abs=1e-10)


def test_without_costs_the_aim_is_the_markowitz_portfolio_traded_at_once() -> None:
    p = gp_policy(COV, LOAD, DECAY, risk_aversion=2.0, cost=1e-9, rho=0.02)
    f = [1.0, -2.0]
    assert p.aim(f) == pytest.approx(p.markowitz(f), rel=1e-6)
    assert p.rate[0][0] == pytest.approx(1.0, abs=1e-6)
    # Markowitz: (gamma Sigma)^-1 B f
    det = 0.04 * 0.09 - 0.01 * 0.01
    mu = [0.02 * 1.0 + 0.01 * -2.0, 0.015 * 1.0 + 0.03 * -2.0]
    want = [
        (0.09 * mu[0] - 0.01 * mu[1]) / (2.0 * det),
        (-0.01 * mu[0] + 0.04 * mu[1]) / (2.0 * det),
    ]
    assert p.markowitz(f) == pytest.approx(want)


def test_aim_in_front_of_the_target_weights_persistent_signals_more() -> None:
    # one asset, three signals with equal loadings: only the decay differs
    cov, loads = [[0.04]], [[0.02, 0.02, 0.02]]
    p = gp_policy(cov, loads, [0.0, 0.01, 0.9], risk_aversion=2.0, cost=20.0, rho=0.02)
    random_walk, slow, fast = p.aim_loadings[0]
    markowitz = p.markowitz_loadings[0][0]
    # a signal that never decays is worth its Markowitz portfolio exactly (the weights on the
    # current and future Markowitz portfolios sum to one); a decaying one is worth less, and the
    # faster it decays the less
    assert random_walk == pytest.approx(markowitz, rel=1e-12)
    assert 0 < fast < slow < markowitz
    assert fast / markowitz < 0.5 < slow / markowitz
    # dearer trading shrinks a fast signal's aim further, a slow one's barely
    cheap = gp_policy(cov, loads, [0.0, 0.01, 0.9], risk_aversion=2.0, cost=0.5, rho=0.02)
    assert cheap.aim_loadings[0][2] > fast
    assert cheap.aim_loadings[0][1] / markowitz > slow / markowitz


def test_a_random_walk_signal_has_the_markowitz_aim_for_any_cost_matrix() -> None:
    p = gp_policy(COV, LOAD, [0.0, 0.0], risk_aversion=2.0, cost=[[2.0, 0.3], [0.3, 4.0]], rho=0.05)
    for row, want in zip(p.aim_loadings, p.markowitz_loadings, strict=True):
        assert row == pytest.approx(want, rel=1e-10)


def _expected_payoff(
    k: float, c: float, sigma: float, load: float, phi: float, gamma: float, lam: float, rho: float
) -> float:
    """Exact expected discounted payoff of ``x_t = x_{t-1} + k (c f_t - x_{t-1})``, one asset and
    one AR(1) signal ``f_{t+1} = (1 - phi) f_t + noise`` (stationary, unit-variance noise), from
    ``x_{-1} = 0``: second-moment recursion, no simulation."""
    psi = 1.0 - phi
    beta = 1.0 - rho
    var_f = 1.0 / (1.0 - psi * psi)
    m_xx, m_xf, total = 0.0, 0.0, 0.0
    for t in range(1200):
        e_xx = (1 - k) ** 2 * m_xx + 2 * (1 - k) * k * c * m_xf + (k * c) ** 2 * var_f
        e_xf = (1 - k) * m_xf + k * c * var_f
        e_dx = k * k * (c * c * var_f - 2 * c * m_xf + m_xx)
        total += beta ** (t + 1) * (load * e_xf - 0.5 * gamma * sigma * e_xx)
        total -= beta**t * 0.5 * lam * sigma * e_dx
        m_xx, m_xf = e_xx, psi * e_xf
    return total


def test_the_closed_form_policy_beats_every_nearby_linear_policy() -> None:
    # independent check of the algebra: the optimum of the expected discounted payoff over the
    # linear feedback policies x_t = x_{t-1} + k (c f_t - x_{t-1}) is the closed form (k*, c*)
    sigma, load, phi, gamma, cost, rho = 0.04, 0.02, 0.1, 5.0, 3.0, 0.02
    p = gp_policy([[sigma]], [[load]], [phi], risk_aversion=gamma, cost=cost, rho=rho)
    k_star, c_star = p.rate[0][0], p.aim_loadings[0][0]
    # a nontrivial policy: neither free trading nor no trading
    assert 0.05 < k_star < 0.95
    best = _expected_payoff(k_star, c_star, sigma, load, phi, gamma, cost, rho)
    for dk, dc in [(0.02, 0), (-0.02, 0), (0, 0.05), (0, -0.05), (0.02, 0.05), (-0.02, -0.05)]:
        k, c = k_star + dk, c_star * (1 + dc)
        assert _expected_payoff(k, c, sigma, load, phi, gamma, cost, rho) < best
    # and it is a smooth maximum: the payoff gap is second order in the perturbation
    small = _expected_payoff(k_star + 1e-3, c_star, sigma, load, phi, gamma, cost, rho)
    large = _expected_payoff(k_star + 1e-2, c_star, sigma, load, phi, gamma, cost, rho)
    assert 0 < best - small < (best - large) / 50


def test_trader_closes_the_gap_geometrically() -> None:
    p = gp_policy([[0.04]], [[0.02]], [0.1], risk_aversion=5.0, cost=3.0, rho=0.02)
    trader = GPTrader(p)
    aim, rate = p.aim([2.0])[0], p.rate[0][0]
    path = [trader.step([2.0])[0] for _ in range(6)]
    for t, x in enumerate(path, start=1):
        assert x == pytest.approx(aim * (1 - (1 - rate) ** t))
    trader.reset()
    assert trader.position == [0.0]
    assert gp_aim_portfolio(
        [2.0], [[0.02]], [0.1], [[0.04]], risk_aversion=5.0, cost=3.0, rho=0.02
    ) == pytest.approx([aim])


def test_general_cost_matrix_trades_towards_the_aim() -> None:
    p = gp_policy(COV, LOAD, DECAY, risk_aversion=2.0, cost=[[2.0, 0.3], [0.3, 4.0]], rho=0.02)
    aim = p.aim([1.0, 1.0])
    x = [0.0, 0.0]
    for _ in range(400):
        x = p.step(x, [1.0, 1.0])
    assert x == pytest.approx(aim, abs=1e-9)  # the fixed point of the partial adjustment
    # the trading-rate matrix has eigenvalues in (0, 1): a stable partial adjustment
    m = p.rate
    tr, det = m[0][0] + m[1][1], m[0][0] * m[1][1] - m[0][1] * m[1][0]
    disc = math.sqrt(max(tr * tr / 4 - det, 0.0))
    assert all(0 < tr / 2 + s * disc < 1 for s in (-1, 1))
    # curvature A is symmetric positive definite
    a = p.curvature
    assert a[0][1] == pytest.approx(a[1][0]) and a[0][0] > 0 and a[0][0] * a[1][1] > a[0][1] ** 2


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"cov": [[1.0, 2.0], [2.0, 1.0]]}, "positive definite"),
        ({"decay": [0.1, 1.5]}, "decay must lie"),
        ({"decay": [0.1]}, "loadings must be"),
        ({"cost": [[1.0, 0.5], [0.0, 1.0]]}, "symmetric"),
        ({"cost": [[1.0, 2.0], [2.0, 1.0]]}, "positive definite"),
        ({"cost": -1.0}, "cost"),
        ({"risk_aversion": 0.0}, "risk_aversion"),
        ({"rho": 1.0}, "rho"),
    ],
)
def test_policy_rejects_bad_inputs(kwargs: dict, match: str) -> None:
    base = {
        "cov": COV,
        "loadings": LOAD,
        "decay": DECAY,
        "risk_aversion": 2.0,
        "cost": 5.0,
        "rho": 0.02,
    }
    base.update(kwargs)
    with pytest.raises(ValueError, match=match):
        gp_policy(**base)


def test_partial_adjust_moves_a_fraction_of_the_way() -> None:
    out = partial_adjust({"A": 0.2, "C": 0.5}, {"A": 0.6, "B": 0.4}, 0.25)
    assert out == pytest.approx({"A": 0.3, "B": 0.1, "C": 0.375})
    assert partial_adjust({"A": 0.2}, {"A": 0.6}, 1.0) == {"A": 0.6}
    with pytest.raises(ValueError, match="rate"):
        partial_adjust({}, {"A": 1.0}, 1.5)


class _Data:
    symbols = ("A", "B")
    now_ns = 0

    def closes(self, symbol: str, n: int) -> list[float]:
        return [1.0] * n

    def current_weights(self) -> dict[str, float]:
        return {"A": 0.2}


def _run_limits(limits: dict) -> dict[str, float]:
    state = State(_Data(), {})
    state.weights = {"A": 0.6, "B": 0.4}
    for step in build_transforms(limits, 1.0, 20):
        assert step(state)
    return state.weights


def test_pipeline_partial_limit_moves_part_of_the_way_to_the_target() -> None:
    assert _run_limits({"partial": 0.25}) == pytest.approx({"A": 0.3, "B": 0.1})
    gp = {"risk_aversion": 2.0, "cost": 5.0, "rho": 0.02}
    rate = gp_trade_rate(**gp)
    assert _run_limits({"partial": gp}) == pytest.approx({"A": 0.2 + rate * 0.4, "B": rate * 0.4})
    # it composes with the change limits that follow it
    assert _run_limits({"partial": 0.5, "delta": 0.05}) == pytest.approx({"A": 0.25, "B": 0.05})
    for bad in (0.0, 1.5, True, {"cost": 1.0}):
        with pytest.raises(ValueError, match="partial"):
            build_transforms({"partial": bad}, 1.0, 20)


# ---------------------------------------------------------------------------------------
# Evidence-aware Kelly and the drawdown cushion
# ---------------------------------------------------------------------------------------


def _expected_max(n_trials: int, sr_variance: float) -> float:
    """Bailey and Lopez de Prado (2014): E[max SR] of ``N`` unskilled trials."""
    z = NormalDist().inv_cdf
    euler = 0.5772156649015329
    return math.sqrt(sr_variance) * (
        (1 - euler) * z(1 - 1 / n_trials) + euler * z(1 - 1 / (n_trials * math.e))
    )


def test_one_trial_is_plain_fractional_kelly() -> None:
    e = kelly_fraction_from_evidence(0.1, 500, 0.01, fraction=0.5)
    assert e.full_kelly == pytest.approx(10.0) and e.adjusted_kelly == pytest.approx(10.0)
    assert e.shrinkage == pytest.approx(1.0) and e.leverage == pytest.approx(5.0)
    assert e.binding == "fraction" and e.drawdown_cap is None
    assert 0.5 < e.dsr < 1.0  # PSR of a 0.1 per-period Sharpe over 500 observations


def test_deflation_subtracts_the_expected_maximum_sharpe() -> None:
    sr, n, trials, var = 0.1, 500, 20, 0.0004
    e = kelly_fraction_from_evidence(sr, n, 0.01, n_trials=trials, sr_variance=var, fraction=1.0)
    hurdle = _expected_max(trials, var)
    assert 0.03 < hurdle < 0.06
    assert e.adjusted_sharpe == pytest.approx(sr - hurdle)
    assert e.leverage == pytest.approx((sr - hurdle) / 0.01)
    assert e.shrinkage == pytest.approx((sr - hurdle) / sr)
    more = kelly_fraction_from_evidence(sr, n, 0.01, n_trials=200, sr_variance=var, fraction=1.0)
    assert more.leverage < e.leverage  # a wider search leaves less of the edge


def test_haircut_methods_use_the_harvey_liu_adjustment() -> None:
    for method in ("bonferroni", "holm", "bhy"):
        e = kelly_fraction_from_evidence(0.3, 400, 0.02, n_trials=30, shrink=method, fraction=1.0)
        assert e.adjusted_sharpe == pytest.approx(
            haircut_sharpe(0.3, 400, 30, method=method)["adjusted_sharpe"]
        )
        assert 0 < e.adjusted_sharpe < 0.3 and e.method == method
    none = kelly_fraction_from_evidence(0.3, 400, 0.02, n_trials=30, shrink="none")
    assert none.adjusted_sharpe == 0.3


def test_an_edge_below_the_hurdle_gets_no_size_and_a_short_edge_keeps_its_sign() -> None:
    e = kelly_fraction_from_evidence(0.03, 250, 0.01, n_trials=100, sr_variance=0.004)
    assert e.adjusted_sharpe == 0.0 and e.leverage == 0.0 and e.shrinkage == 0.0
    short = kelly_fraction_from_evidence(
        -0.2, 250, 0.01, n_trials=5, sr_variance=0.001, fraction=1.0
    )
    assert short.adjusted_sharpe == pytest.approx(-(0.2 - _expected_max(5, 0.001)))
    assert short.leverage < 0 < short.full_kelly * -1


def test_the_best_of_many_zero_skill_strategies_is_not_sized_like_a_skilled_one() -> None:
    rng = random.Random(7)
    n, trials = 250, 50
    sharpes = []
    for _ in range(trials):
        r = [rng.gauss(0, 0.01) for _ in range(n)]
        sharpes.append(statistics.fmean(r) / statistics.stdev(r))
    best = max(sharpes)
    naive = kelly_fraction_from_evidence(best, n, 0.01, shrink="none")
    deflated = kelly_fraction_from_evidence(
        best, n, 0.01, n_trials=trials, sr_variance=statistics.pvariance(sharpes)
    )
    assert naive.leverage > 5.0  # naive Kelly bets 5.8x on noise
    assert deflated.leverage == 0.0
    skilled = kelly_fraction_from_evidence(
        0.25, n, 0.01, n_trials=trials, sr_variance=statistics.pvariance(sharpes)
    )
    assert skilled.leverage > 0.5 * 0.25 / 0.01 * 0.5  # a real edge survives the deflation


def test_drawdown_probability_cap_bounds_the_kelly_multiple() -> None:
    cap = kelly_fraction_for_drawdown_probability(0.5, 0.1)  # P(touch 50 %) <= 10 %
    assert cap == pytest.approx(2 / (1 + math.log(0.1) / math.log(0.5)))
    assert kelly_drawdown_probability(0.5, cap) == pytest.approx(0.1)
    e = kelly_fraction_from_evidence(
        0.1, 500, 0.01, fraction=1.0, drawdown_x=0.5, drawdown_probability=0.1
    )
    assert e.fraction == pytest.approx(cap) and e.binding == "drawdown"
    assert e.leverage == pytest.approx(cap * 10.0)
    # a loose target does not bind
    loose = kelly_fraction_from_evidence(
        0.1, 500, 0.01, fraction=0.25, drawdown_x=0.5, drawdown_probability=0.4
    )
    assert loose.fraction == 0.25 and loose.binding == "fraction" and loose.drawdown_cap > 0.25
    capped = kelly_fraction_from_evidence(0.1, 500, 0.01, fraction=1.0, max_leverage=3.0)
    assert capped.leverage == 3.0 and capped.binding == "max_leverage"


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"n_trials": 10}, "needs sr_variance"),
        ({"fraction": 1.5}, r"\(0, 1\]"),
        ({"drawdown_x": 0.5}, "together"),
        ({"n_obs": 1}, "n_obs"),
        ({"shrink": "magic"}, "shrink must be one of"),
        ({"sigma": 0.0}, "sigma"),
        ({"n_trials": 0}, "n_trials"),
    ],
)
def test_evidence_kelly_rejects_bad_inputs(kwargs: dict, match: str) -> None:
    base = {"sharpe": 0.1, "n_obs": 500, "sigma": 0.01}
    base.update(kwargs)
    with pytest.raises(ValueError, match=match):
        kelly_fraction_from_evidence(**base)


def test_from_returns_uses_the_sample_moments() -> None:
    rng = random.Random(11)
    r = [rng.gauss(0.002, 0.01) for _ in range(500)]
    e = kelly_fraction_from_returns(r, fraction=1.0, shrink="none")
    assert e.sharpe == pytest.approx(statistics.fmean(r) / statistics.stdev(r))
    assert e.sigma == pytest.approx(statistics.stdev(r))
    assert e.leverage == pytest.approx(e.sharpe / e.sigma)
    with pytest.raises(ValueError, match="at least 4"):
        kelly_fraction_from_returns([0.01, 0.02])
    with pytest.raises(ValueError, match="zero variance"):
        kelly_fraction_from_returns([0.01] * 10)


def _ctx(equity: int, price: str = "50") -> SimpleNamespace:
    return SimpleNamespace(
        instruments={"A": Instrument("A", lot_size=D(100))},
        portfolio=SimpleNamespace(equity=D(equity), cash=D(equity)),
        price=lambda s: D(price),
    )


def test_evidence_kelly_sizer_commits_the_adjusted_leverage_of_equity() -> None:
    sizer = sizer_from_spec(
        {"name": "evidence_kelly", "sharpe": 0.1, "n_obs": 500, "sigma": 0.01, "fraction": 0.05,
         "max_leverage": 1.0}
    )  # fmt: skip
    assert isinstance(sizer, EvidenceKelly) and sizer.leverage == pytest.approx(0.5)
    # 0.5 * 1,000,000 / 50 = 10,000 shares
    assert sizer.quantity(_ctx(1_000_000), "A") == 10_000
    # evidence that does not clear the hurdle sizes to nothing
    none = EvidenceKelly(0.03, 250, 0.01, n_trials=100, sr_variance=0.004)
    assert none.leverage == 0.0 and none.quantity(_ctx(1_000_000), "A") == 0
    assert EvidenceKelly(0.1, 500, 0.01, max_fraction=0.1).quantity(_ctx(1_000_000), "A") == 2000
    with pytest.raises(ValueError, match="needs sr_variance"):
        sizer_from_spec({"name": "evidence_kelly", "sharpe": 0.1, "n_obs": 500, "sigma": 0.01,
                         "n_trials": 5})  # fmt: skip
    rng = random.Random(5)
    built = EvidenceKelly.from_returns([rng.gauss(0.003, 0.01) for _ in range(300)], fraction=0.5)
    assert 0 < built.leverage <= 1.0


class _Enter(Strategy):
    name = "enter"

    def __init__(self, sizer) -> None:
        super().__init__()
        self.sizer = sizer

    def on_bar(self, ctx: Context) -> None:
        if ctx.ts_ns // NS_PER_DAY == 1:
            self.sizer.order(ctx, "A", "long")


def test_the_new_sizers_run_through_the_engine() -> None:
    bars = [Bar("A", (i + 1) * NS_PER_DAY, D(50), D(50), D(50), D(50), D(10**6)) for i in range(4)]
    for sizer, want in (
        (EvidenceKelly(0.1, 500, 0.01, fraction=0.05), 10_000),  # leverage 0.5
        (DrawdownCushion({"name": "percent", "percent": 40}, alpha=0.8), 8000),  # at the peak
    ):
        result = run_backtest(
            MarketData.from_bars(bars),
            {"A": Instrument("A", lot_size=D(100))},
            _Enter(sizer),
            BacktestConfig(initial_cash=D(1_000_000)),
        )
        assert [f.quantity for f in result.fills] == [D(want)]


def test_gz_cushion_scale_by_hand() -> None:
    assert gz_cushion_scale(100, 100, 0.8) == 1.0
    assert gz_cushion_scale(90, 100, 0.8) == pytest.approx(0.5)  # (90 - 80) / (100 - 80)
    assert gz_cushion_scale(80, 100, 0.8) == 0.0 and gz_cushion_scale(70, 100, 0.8) == 0.0
    # normalise=False: with k = mu / sigma^2 it is the Grossman-Zhou risky amount
    mu, sigma = 0.08, 0.2
    k = mu / sigma**2
    raw = gz_cushion_scale(90, 100, 0.8, normalise=False)
    assert raw == pytest.approx(10 / 90)
    assert k * 90 * raw == pytest.approx(gz_risky_allocation(90, 100, 0.8, mu, sigma))
    with pytest.raises(ValueError, match="running_max"):
        gz_cushion_scale(110, 100, 0.8)
    with pytest.raises(ValueError, match="alpha"):
        gz_cushion_scale(90, 100, 1.0)


def test_drawdown_cushion_scales_the_inner_size_and_remembers_the_peak() -> None:
    sizer = sizer_from_spec(
        {"name": "drawdown_cushion", "inner": {"name": "percent", "percent": 50}, "alpha": 0.8}
    )
    assert isinstance(sizer, DrawdownCushion)
    full = sizer.quantity(_ctx(1_000_000), "A")  # at the peak: 500,000 / 50
    assert full == 10_000 and sizer.peak == D(1_000_000)
    # equity falls 10 %: cushion (900 - 800) / (1000 - 800) = 0.5 of the inner size at that equity
    assert sizer.quantity(_ctx(900_000), "A") == int(D("0.5") * D(450_000) / 50 / 100) * 100
    assert sizer.quantity(_ctx(800_000), "A") == 0  # at the floor: no new position
    assert sizer.quantity(_ctx(700_000), "A") == 0
    assert sizer.peak == D(1_000_000)  # the maximum is kept through the drawdown
    assert sizer.quantity(_ctx(1_100_000), "A") > 10_000 * 0.9  # a new high resets the cushion
    sizer.reset()
    assert sizer.peak is None
    seeded = DrawdownCushion("percent", 0.5, peak=2_000_000)
    assert seeded.scale(_ctx(1_500_000)) == pytest.approx(0.5)  # (1.5 - 1.0) / (2.0 - 1.0)
    for bad in (1.0, -0.1):
        with pytest.raises(ValueError, match="alpha"):
            DrawdownCushion("percent", bad)
    with pytest.raises(ValueError, match="unknown sizer"):
        DrawdownCushion("nope")
