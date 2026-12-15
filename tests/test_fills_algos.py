"""Execution algorithms through the bar engine (hand-computed schedules)."""

from __future__ import annotations

import math
from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from vietquant.backtest.algos import (
    AlgoStrategy,
    ChildSpec,
    Iceberg,
    Pov,
    SpreadGated,
    Twap,
    Vwap,
    corwin_schultz_spread,
)
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.strategy import Context, Strategy
from vietquant.core.domain import NS_PER_DAY, Bar, Instrument, to_ns
from vietquant.data.bars import MarketData
from vietquant.markets import get_rulebook

D = Decimal
INST = Instrument("A", lot_size=D(100))


def bars(closes, volume=10_000, spread="0") -> list[Bar]:
    out = []
    for i, c in enumerate(closes):
        c = D(str(c))
        out.append(
            Bar("A", (i + 1) * NS_PER_DAY, c, c + D(spread), c - D(spread), c, _vol(volume, i))
        )
    return out


def _vol(volume, i) -> Decimal:
    return D(volume(i) if callable(volume) else volume)


class Parent(Strategy):
    """Submits one parent order at bar ``at`` and records everything it hears."""

    name = "parent"

    def __init__(self, quantity: int, at: int = 1, **order) -> None:
        super().__init__()
        self.quantity, self.at, self.order = quantity, at, order
        self.parent_id = None
        self.fills = []

    def on_bar(self, ctx: Context) -> None:
        if ctx.ts_ns // NS_PER_DAY == self.at and self.parent_id is None:
            self.parent_id = ctx.order("A", D(self.quantity), **self.order)

    def on_fill(self, ctx: Context, fill) -> None:
        self.fills.append(fill)


def run(rows, wrapper_factory: Callable[[Strategy], AlgoStrategy], quantity, at=1, **config):
    data = MarketData.from_bars(rows)
    inner = Parent(quantity, at, **config.pop("order", {}))
    algo = wrapper_factory(inner)
    config.setdefault("initial_cash", D(10_000_000))
    result = run_backtest(data, {"A": INST}, algo, BacktestConfig(**config))
    return result, algo, inner


def per_bar_quantities(result) -> list[tuple[int, Decimal]]:
    return [(f.ts_ns // NS_PER_DAY, f.quantity) for f in result.fills]


# -- TWAP -----------------------------------------------------------------------------


def test_twap_slices_are_lot_multiples_that_sum_to_the_parent():
    result, algo, inner = run(bars([100] * 8), lambda s: AlgoStrategy(s, Twap(slices=4)), 1000)
    # 10 lots over 4 slices: 3, 3, 2, 2 -- arrival bar 1, children trade from bar 2
    assert per_bar_quantities(result) == [(2, D(300)), (3, D(300)), (4, D(200)), (5, D(200))]
    assert sum(f.quantity for f in result.fills) == 1000
    assert all(f.quantity % 100 == 0 for f in result.fills)
    assert inner.parent_id < 0
    assert {f.order_id for f in inner.fills} == {
        inner.parent_id
    }  # fills are reported as the parent


@pytest.mark.parametrize("lots,slices", [(7, 3), (1, 5), (12, 12), (100, 7)])
def test_twap_schedule_conserves_lots(lots, slices):
    schedule = Twap(slices=slices).schedule(lots)
    assert sum(schedule) == lots and len(schedule) == slices
    assert max(schedule) - min(schedule) <= 1
    assert schedule == sorted(schedule, reverse=True)


def test_twap_every_and_catch_up_after_a_capped_slice():
    # every second bar; the engine caps a bar at 10% of 10k = 1000, so a 1500 slice part-fills
    result, algo, _ = run(
        bars([100] * 12),
        lambda s: AlgoStrategy(s, Twap(slices=2, every=2)),
        3000,
        max_participation=D("0.1"),
    )
    got = per_bar_quantities(result)
    assert sum(q for _, q in got) == 3000
    assert got[0] == (2, D(1000))  # slice 1 wanted 1500, got 1000; the rest is carried
    assert algo.reports()[0].status == "done"


def test_twap_implementation_shortfall_matches_hand_computation():
    closes = [100, 100, 101, 102, 103, 104, 105, 106]  # opens drift up one per bar
    result, algo, _ = run(bars(closes), lambda s: AlgoStrategy(s, Twap(slices=4)), 1000)
    (report,) = algo.reports()
    # decision price = close of bar 1 = 100; children execute at the open of bars 2..5
    fills = {ts: (q, D(closes[ts - 1])) for ts, q in per_bar_quantities(result)}
    want = sum(q * (p - 100) for q, p in fills.values())
    assert report.decision_price == 100
    assert report.shortfall == want == 300 * 0 + 300 * 1 + 200 * 2 + 200 * 3
    assert report.avg_price == sum(q * p for q, p in fills.values()) / 1000
    assert report.shortfall_bps == (report.avg_price - 100) / 100 * 10_000
    assert report.opportunity == 0 and report.status == "done"
    assert report.children and report.filled == 1000


def test_sell_shortfall_sign():
    closes = [100, 100, 99, 98, 97]
    data = MarketData.from_bars(bars(closes))
    inner = Parent(-400)
    algo = AlgoStrategy(inner, Twap(slices=2))
    run_backtest(
        data,
        {"A": INST},
        algo,
        BacktestConfig(initial_cash=D(1_000_000), allow_short=True, max_leverage=D(5)),
    )
    (report,) = algo.reports()
    # sold 200 at 100 (bar 2 open) and 200 at 99 (bar 3 open) against a decision price of 100
    assert report.side == "sell" and report.shortfall == 200 * 0 + 200 * 1


# -- POV ------------------------------------------------------------------------------


@pytest.mark.parametrize(("quantity", "rate"), [(3500, "0.1"), (10_000, "0.05"), (500, "0.2")])
def test_pov_finishes_in_ceil_bars_and_never_exceeds_the_rate(quantity, rate):
    volume = 10_000
    result, algo, _ = run(
        bars([100] * 60, volume),
        lambda s: AlgoStrategy(s, Pov(D(rate))),
        quantity,
        max_participation=D(rate),
    )
    sizes = [q for _, q in per_bar_quantities(result)]
    assert all(q <= D(rate) * volume for q in sizes)
    assert sum(sizes) == quantity
    assert len(sizes) == math.ceil(quantity / (float(rate) * volume))
    assert [ts for ts, _ in per_bar_quantities(result)] == list(range(2, 2 + len(sizes)))


def test_pov_max_slice_and_follows_volume():
    volumes = [10_000, 20_000, 5_000, 10_000, 10_000, 10_000, 10_000]
    result, _, _ = run(
        bars([100] * 7, lambda i: volumes[i]),
        lambda s: AlgoStrategy(s, Pov(D("0.1"), max_slice=D(1500))),
        3000,
    )
    # slice sent at bar t is rate * volume(bar t): 1000, 2000 -> capped 1500, 500
    assert per_bar_quantities(result) == [(2, D(1000)), (3, D(1500)), (4, D(500))]


# -- VWAP -----------------------------------------------------------------------------


def test_vwap_follows_an_explicit_profile_cumulatively():
    result, _, _ = run(bars([100] * 8), lambda s: AlgoStrategy(s, Vwap([1, 2, 3, 4])), 1000)
    # cumulative targets floor(10 * [.1, .3, .6, 1]) = 1, 3, 6, 10 lots
    assert per_bar_quantities(result) == [(2, D(100)), (3, D(200)), (4, D(300)), (5, D(400))]


def test_vwap_rounds_down_cumulatively_and_ends_on_the_horizon():
    result, _, _ = run(bars([100] * 8), lambda s: AlgoStrategy(s, Vwap([1, 1, 1])), 700)
    # 7 lots, thirds: floor(7/3)=2, floor(14/3)=4, then all 7
    assert per_bar_quantities(result) == [(2, D(200)), (3, D(200)), (4, D(300))]


def test_vwap_historical_profile_uses_same_phase_volume():
    pattern = [10, 20, 30, 40]  # session of 4 bars, repeated
    rows = bars([100] * 24, lambda i: pattern[i % 4] * 100)
    # arrive at bar 8 (index 7, phase 3): the next bars (phase 0..3) are the next session
    result, _, _ = run(
        rows,
        lambda s: AlgoStrategy(s, Vwap("historical", horizon=4, lookback=2)),
        1000,
        at=8,
    )
    assert per_bar_quantities(result) == [(9, D(100)), (10, D(200)), (11, D(300)), (12, D(400))]


def test_vwap_without_history_is_uniform():
    result, _, _ = run(
        bars([100] * 8), lambda s: AlgoStrategy(s, Vwap("historical", horizon=4)), 800, at=1
    )
    assert [q for _, q in per_bar_quantities(result)] == [D(200)] * 4


def test_vwap_validation():
    with pytest.raises(ValueError):
        Vwap([])
    with pytest.raises(ValueError):
        Vwap([1, -1])
    with pytest.raises(ValueError):
        Vwap("historical")  # needs horizon
    with pytest.raises(ValueError):
        Vwap([1, 2], horizon=3)


# -- Iceberg --------------------------------------------------------------------------


def test_iceberg_shows_one_display_at_a_time():
    rows = [
        Bar("A", (i + 1) * NS_PER_DAY, D(100), D(101), D(99), D(100), D(10_000)) for i in range(10)
    ]
    result, algo, _ = run(
        rows,
        lambda s: AlgoStrategy(s, Iceberg(D(200))),
        1000,
        order={"limit": D(100)},
    )
    assert per_bar_quantities(result) == [(i, D(200)) for i in range(2, 7)]
    assert all(f.price == D(100) for f in result.fills)
    assert algo.reports()[0].filled == 1000


def test_iceberg_refresh_delay_and_passive_price():
    rows = [
        Bar("A", (i + 1) * NS_PER_DAY, D(100), D(101), D(97), D(100), D(10_000)) for i in range(12)
    ]
    result, _, _ = run(
        rows, lambda s: AlgoStrategy(s, Iceberg(D(200), refresh=1, offset_ticks=100)), 600
    )
    # no parent limit: buys 100 ticks (1.00) below the close, at 99; an idle bar between displays
    assert [ts for ts, _ in per_bar_quantities(result)] == [2, 4, 6]
    assert all(f.price == D(99) for f in result.fills)


def test_iceberg_validation():
    with pytest.raises(ValueError):
        Iceberg(D(0))
    with pytest.raises(ValueError):
        Iceberg(D(1), refresh=-1)


# -- spread gate ----------------------------------------------------------------------


def test_corwin_schultz_matches_a_hand_computed_value():
    h = 0.01
    hi, lo = math.exp(h), 1.0  # two identical bars with ln(H/L) = 0.01
    # beta = 2h^2, gamma = h^2, k = 3 - 2 sqrt 2 => alpha = h, spread = 2 tanh(h / 2)
    assert corwin_schultz_spread(hi, lo, hi, lo) == pytest.approx(2 * math.tanh(h / 2), rel=1e-9)
    assert corwin_schultz_spread(100, 100, 100, 100) == 0.0
    # a gap between bars makes gamma large and the (negative) estimate is floored at zero
    assert corwin_schultz_spread(101, 100, 111, 110) == 0.0


def test_spread_gate_holds_orders_while_the_spread_is_wide_and_catches_up():
    wide_bars = {2, 3}  # estimated spreads, by bar number

    def estimator(view) -> float:
        return 0.01 if view.ts_ns // NS_PER_DAY in wide_bars else 0.0001

    result, _, _ = run(
        bars([100] * 10),
        lambda s: AlgoStrategy(s, SpreadGated(Twap(slices=4), 20, estimator=estimator)),
        1000,
    )
    # twap cumulative targets after bars 1..4 are 300, 600, 800, 1000; bars 2 and 3 are gated, so
    # bar 4 sends everything still due (cumulative target 1000 minus the 300 already sent)
    got = per_bar_quantities(result)
    assert got[0][0] == 2  # bar 1 (the arrival bar) was open: first slice trades at bar 2
    assert [q for _, q in got] == [D(300), D(700)]  # bars 2 and 5: gate shut on bars 2-3
    assert got[1][0] == 5


def test_spread_gate_forces_open_after_max_wait():
    result, _, _ = run(
        bars([100] * 10),
        lambda s: AlgoStrategy(
            s, SpreadGated(Twap(slices=1), 1, max_wait=3, estimator=lambda v: 0.5)
        ),
        500,
    )
    # the gate stays shut on the arrival bar and the next one, then is forced open on the third
    assert per_bar_quantities(result) == [(4, D(500))]


def test_spread_gate_default_estimator_needs_two_bars():
    rows = bars([100] * 6, spread="5")  # a 10% high-low range every bar: a very wide estimate
    result, _, _ = run(rows, lambda s: AlgoStrategy(s, SpreadGated(Twap(slices=1), 1.0)), 100, at=3)
    assert per_bar_quantities(result) == []  # never open, never forced
    # with a single bar of history there is no estimate and the gate stays open
    early, _, _ = run(rows, lambda s: AlgoStrategy(s, SpreadGated(Twap(slices=1), 1.0)), 100, at=1)
    assert per_bar_quantities(early) == [(2, D(100))]
    calm = bars([100] * 6)
    result, _, _ = run(calm, lambda s: AlgoStrategy(s, SpreadGated(Twap(slices=1), 1.0)), 100)
    assert per_bar_quantities(result) == [(2, D(100))]


# -- wrapper plumbing and VN options ---------------------------------------------------


def test_orders_that_are_not_selected_pass_through_and_by_tag_routes():
    class Mixed(Strategy):
        name = "mixed"

        def __init__(self) -> None:
            super().__init__()
            self.ids: dict[str, int] = {}

        def on_bar(self, ctx: Context) -> None:
            if ctx.ts_ns // NS_PER_DAY == 1:
                self.ids["small"] = ctx.order("A", D(100))
                self.ids["big"] = ctx.order("A", D(400))
                self.ids["tagged"] = ctx.order("A", D(200), tag="slow")

    inner = Mixed()
    algo = AlgoStrategy(inner, Twap(slices=2), by_tag={"slow": Pov(D("0.5"))}, min_quantity=D(300))
    result = run_backtest(
        MarketData.from_bars(bars([100] * 6)),
        {"A": INST},
        algo,
        BacktestConfig(initial_cash=D(1_000_000)),
    )
    assert inner.ids["small"] > 0  # an engine order id, not a parent
    assert inner.ids["big"] < 0 and inner.ids["tagged"] < 0
    first = [f for f in result.fills if f.order_id == inner.ids["small"]]
    assert [f.quantity for f in first] == [D(100)]
    assert sum(f.quantity for f in result.fills) == 700


def test_cancelling_a_parent_stops_the_children():
    class Canceller(Parent):
        def on_bar(self, ctx: Context) -> None:
            super().on_bar(ctx)
            if ctx.ts_ns // NS_PER_DAY == 3:
                assert ctx.cancel(self.parent_id) is True
                assert ctx.cancel(self.parent_id) is False

    inner = Canceller(1000)
    algo = AlgoStrategy(inner, Twap(slices=10))
    result = run_backtest(
        MarketData.from_bars(bars([100] * 10)),
        {"A": INST},
        algo,
        BacktestConfig(initial_cash=D(1_000_000)),
    )
    (report,) = algo.reports()
    assert report.status == "cancelled"
    assert [ts for ts, _ in per_bar_quantities(result)] == [2, 3]  # slices sent at bars 1 and 2
    assert report.opportunity == 0 and report.filled == 200


def test_unfinished_parent_reports_opportunity_cost():
    closes = [100, 100, 100, 110, 120]
    data = MarketData.from_bars(bars(closes))
    algo = AlgoStrategy(Parent(1000), Pov(D("0.1")), max_child_qty=D(100))
    run_backtest(data, {"A": INST}, algo, BacktestConfig(initial_cash=D(1_000_000)))
    (report,) = algo.reports()
    assert report.status == "unfilled"
    assert report.filled == 400  # 100 per bar on bars 2..5
    assert report.opportunity == (120 - 100) * 600  # remainder marked at the last close


def test_explicit_band_override_pauses_slicing_on_a_locked_bar():
    # bar 3 is flat at +7% over bar 2's close: ceiling-locked, so no buy slice is sent from it
    closes = [100, 100, 107, 107, 107, 107]
    rows = [
        Bar("A", (i + 1) * NS_PER_DAY, D(c), D(c), D(c), D(c), D(10_000))
        for i, c in enumerate(closes)
    ]
    result, _, _ = run(
        rows,
        lambda s: AlgoStrategy(s, Twap(slices=4), band=D("0.07")),
        400,
    )
    # slices sent at bars 1, 2 trade at bars 2, 3; bar 3 is locked so its slice is not sent, and the
    # next bar's cumulative target catches up (the last two slices at once)
    assert per_bar_quantities(result) == [(2, D(100)), (3, D(100)), (5, D(200))]


def _hose_rows(closes, flat_from=None):
    base = to_ns(datetime(2024, 3, 4, 8, tzinfo=UTC))  # a Monday
    rows = []
    for i, c in enumerate(closes):
        c = D(c)
        wide = c if flat_from is not None and i >= flat_from else None
        rows.append(
            Bar("A", base + i * NS_PER_DAY, c, wide or c + 100, wide or c - 100, c, D(10_000))
        )
    return rows


def test_rules_derived_ceiling_lock_pauses_buy_slices():
    # 100,000 + 7% = 107,000 is the HOSE ceiling: bar 3 sits flat on it, so it is locked
    rules = {"A": get_rulebook("vn.hose")}
    rows = _hose_rows([100_000, 100_000, 107_000, 107_000, 107_000, 107_000], flat_from=2)
    result, _, _ = run(
        rows,
        lambda s: AlgoStrategy(s, Twap(slices=4), rules=rules),
        400,
        at=rows[0].ts_ns // NS_PER_DAY,
        initial_cash=D(10**9),
    )
    assert [(f.ts_ns - rows[0].ts_ns) // NS_PER_DAY + 1 for f in result.fills] == [2, 3, 5]
    # one tick short of the ceiling is not a lock
    rows = _hose_rows([100_000, 100_000, 106_900, 106_900, 106_900, 106_900], flat_from=2)
    result, _, _ = run(
        rows,
        lambda s: AlgoStrategy(s, Twap(slices=4), rules=rules),
        400,
        at=rows[0].ts_ns // NS_PER_DAY,
        initial_cash=D(10**9),
    )
    assert len(result.fills) == 4


def test_rules_floor_lock_blocks_sells_not_buys():
    rules = get_rulebook("vn.hose")  # one Rulebook for every symbol
    rows = _hose_rows([100_000, 100_000, 93_000, 93_000, 93_000, 93_000], flat_from=2)
    buy, _, _ = run(
        rows,
        lambda s: AlgoStrategy(s, Twap(slices=4), rules=rules),
        400,
        at=rows[0].ts_ns // NS_PER_DAY,
        initial_cash=D(10**9),
    )
    assert len(buy.fills) == 4  # the floor does not stop buying
    algo = AlgoStrategy(Parent(-400, at=rows[0].ts_ns // NS_PER_DAY), Twap(slices=4), rules=rules)
    sell = run_backtest(
        MarketData.from_bars(rows),
        {"A": INST},
        algo,
        BacktestConfig(initial_cash=D(10**9), allow_short=True, max_leverage=D(5)),
    )
    assert [(f.ts_ns - rows[0].ts_ns) // NS_PER_DAY + 1 for f in sell.fills] == [2, 3, 5]


def test_wrapper_validation():
    inner = Parent(100)
    with pytest.raises(ValueError):
        AlgoStrategy(inner)
    with pytest.raises(ValueError):
        AlgoStrategy(inner, Twap(), max_child_qty=D(0))
    with pytest.raises(ValueError):
        AlgoStrategy(inner, Twap(), band=D(2))
    with pytest.raises(ValueError):
        AlgoStrategy("x", Twap())  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ChildSpec(D(1), "limit")
    with pytest.raises(ValueError):
        Twap(slices=0)
    with pytest.raises(ValueError):
        Pov(D(0))
