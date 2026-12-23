"""Conditional and contingent orders in the bar engine, against hand-computed oracles."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal

import pytest

from vietquant import markets
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.exits import ExitRules, ExitStrategy
from vietquant.backtest.result import BacktestResult
from vietquant.backtest.strategy import Context, Strategy
from vietquant.core.domain import (
    Bar,
    ContingencyKind,
    Instrument,
    Order,
    OrderStatus,
    OrderType,
    Side,
    TimeInForce,
    Trail,
    TrailKind,
    to_ns,
)
from vietquant.data.bars import MarketData

D = Decimal
START = datetime(2025, 1, 1, tzinfo=UTC)
Step = Callable[[Context], object]
A = "A"


def make_bars(rows, start=START, vol=10**6) -> list[Bar]:
    out = []
    for i, row in enumerate(rows):
        o, h, low, c = row[:4]
        v = row[4] if len(row) > 4 else vol
        ts = to_ns(start + timedelta(days=i + 1))
        out.append(Bar(A, ts, D(str(o)), D(str(h)), D(str(low)), D(str(c)), D(v)))
    return out


class Scripted(Strategy):
    name = "scripted"

    def __init__(self, plan: dict[int, Step], on_fill=None) -> None:
        super().__init__()
        self.plan, self.hook = plan, on_fill
        self.i = -1
        self.seen: dict[int, object] = {}

    def on_start(self, ctx: Context) -> None:
        self.i = -1

    def on_bar(self, ctx: Context) -> None:
        self.i += 1
        step = self.plan.get(self.i)
        if step is not None:
            self.seen[self.i] = step(ctx)

    def on_fill(self, ctx: Context, fill) -> None:
        if self.hook is not None:
            self.hook(ctx, fill, self.i)


def run(rows, plan, *, tick="0.01", lot="1", on_fill=None, **config) -> BacktestResult:
    bars = make_bars(rows)
    inst = {A: Instrument(A, tick_size=D(tick), lot_size=D(lot))}
    return run_backtest(
        MarketData.from_bars(bars),
        inst,
        Scripted(plan, on_fill),
        BacktestConfig(initial_cash=D(1_000_000), **config),
    )


def record(result: BacktestResult, order_id: int):
    return next(r for r in result.orders if r.order.id == order_id)


def prices(result: BacktestResult) -> list[tuple[str, Decimal, Decimal]]:
    return [(f.side.value, f.quantity, f.price) for f in result.fills]


def flat(result: BacktestResult) -> bool:
    return all(p.quantity == 0 for p in result.final_positions)


def buy(qty=10, **kw) -> Step:
    return lambda ctx: ctx.order(A, D(qty), **kw)


FLAT = (100, 101, 99, 100)


# --------------------------------------------------------------------------- stops


def protective(kind: str, price: Decimal, below: Decimal) -> Strategy:
    """Buys 1,000 on the first bar and protects them ``below`` (a fraction) in one of the ways."""
    level = price * (1 - below)
    if kind == "exits block":
        return ExitStrategy(Scripted({0: buy(1000)}), ExitRules(stop_loss_pct=below))
    steps: dict[str, dict[int, Step]] = {
        "bracket": {0: lambda ctx: ctx.bracket(A, D(1000), stop=level, target=price * 2)},
        "stop": {0: buy(1000), 1: lambda ctx: ctx.stop(A, D(-1000), level, reduce_only=True)},
        "trail": {0: buy(1000), 1: lambda ctx: ctx.trailing_stop(A, D(-1000), f"{below * 100}%")},
        "amended stop": {
            0: buy(1000),
            1: lambda ctx: ctx.stop(A, D(-1000), level, reduce_only=True),
            2: lambda ctx: ctx.modify(ctx.open_orders()[0].id, trigger=level),
        },
    }
    return Scripted(steps[kind])


@pytest.mark.parametrize("kind", ["exits block", "bracket", "stop", "trail", "amended stop"])
@pytest.mark.parametrize(
    ("venue", "price", "below", "tick", "fires"),
    [
        ("vn.hnx", 9_900, "0.01", 100, 9_800),  # 9,801 is between two steps
        ("vn.hnx", 2_900, "0.03", 100, 2_800),
        ("vn.upcom", 1_000, "0.05", 100, 900),
        ("vn.hose", 1_500, "0.005", 10, 1_490),
        ("vn.hnx", 25_000, "0.031", 100, 24_300),  # 24,225 is still rounded up
        (None, 1_000, "0.05", 100, 900),  # no venue rules: the instrument's own tick
    ],
)
def test_a_stop_narrower_than_a_price_step_does_not_sell_at_the_entry_price(
    kind: str, venue: str | None, price: int, below: str, tick: int, fires: int
) -> None:
    def held(low: int) -> BacktestResult:
        rows = [(price,) * 4] * 8 + [(price, price, low, price)] + [(price,) * 4] * 3
        day, stamps = date(2025, 3, 3), []
        while len(stamps) < len(rows):  # no bars on Saturday and Sunday
            if day.weekday() < 5:
                stamps.append(to_ns(datetime.combine(day, time(8), UTC)))
            day += timedelta(days=1)
        bars = [
            Bar(A, ts, *(D(x) for x in row), D(10**7)) for ts, row in zip(stamps, rows, strict=True)
        ]
        return run_backtest(
            MarketData.from_bars(bars),
            {A: Instrument(A, tick_size=D(1 if venue else tick), lot_size=D(100), currency="VND")},
            protective(kind, D(price), D(below)),
            BacktestConfig(
                initial_cash=D(10**9),
                base_currency="VND",
                markets={} if venue is None else {A: markets.get_rulebook(venue)},
            ),
        )

    assert not flat(held(fires + tick))  # one step above, for most the entry price: nothing
    sold = [f.price for f in held(fires).fills if f.side is Side.SELL]
    assert sold == [D(fires)]


def test_the_exits_block_keeps_its_stop_below_the_fill_price_not_only_the_last_close():
    """Bought at the open, 9,900; the day closes at 10,000.  1% below the fill is 9,801."""
    up = [(9_900,) * 4, (9_900, 10_000, 9_900, 10_000)]
    rules = ExitRules(stop_loss_pct=D("0.01"))
    for low, sold in ((9_900, []), (9_800, [D(9_800)])):
        bars = make_bars([*up, *[(10_000, 10_000, low, 10_000)] * 3])
        result = run_backtest(
            MarketData.from_bars(bars),
            {A: Instrument(A, tick_size=D(100))},
            ExitStrategy(Scripted({0: buy(10)}), rules),
            BacktestConfig(initial_cash=D(1_000_000)),
        )
        assert [f.price for f in result.fills if f.side is Side.SELL] == sold


def test_a_breakout_buy_stop_is_not_rounded_down_onto_the_market():
    """1% above 9,900 is 9,999; with a step of 100 the order waits for 10,000."""
    still = [(9_900,) * 4] * 4
    plan = {0: lambda ctx: ctx.stop(A, D(100), D(9_999))}
    assert prices(run(still, plan, tick="100")) == []
    rows = [*still, (9_900, 10_100, 9_900, 10_100)]
    assert prices(run(rows, plan, tick="100")) == [("buy", D(100), D(10_000))]


def test_gap_through_a_sell_stop_fills_at_the_open_not_the_stop():
    rows = [FLAT, (100, 102, 99, 101), (92, 93, 90, 91), (91, 92, 90, 91)]
    plan = {0: buy(), 1: lambda ctx: ctx.stop(A, D(-10), D(95), reduce_only=True)}
    result = run(rows, plan)
    assert prices(result) == [("buy", D(10), D(100)), ("sell", D(10), D(92))]
    assert result.fills[1].ts_ns == to_ns(START + timedelta(days=3))


def test_intrabar_touch_fills_a_sell_stop_at_the_stop_price():
    rows = [FLAT, (100, 102, 99, 101), (99, 100, 94, 96), (96, 97, 95, 96)]
    plan = {0: buy(), 1: lambda ctx: ctx.stop(A, D(-10), D(95), reduce_only=True)}
    result = run(rows, plan)
    assert prices(result)[1] == ("sell", D(10), D(95))
    assert result.fills[1].liquidity.value == "taker"


def test_buy_stop_mirrors_the_sell_stop_for_a_short_position():
    gap = [FLAT, (100, 101, 99, 100), (108, 110, 107, 109)]
    touch = [FLAT, (100, 101, 99, 100), (103, 106, 102, 105)]
    plan = {0: buy(-10), 1: lambda ctx: ctx.stop(A, D(10), D(105), reduce_only=True)}
    assert prices(run(gap, plan))[1] == ("buy", D(10), D(108))
    assert prices(run(touch, plan))[1] == ("buy", D(10), D(105))


def test_market_if_touched_sells_into_strength_with_the_gap_rule():
    plan = {0: buy(), 1: lambda ctx: ctx.order(A, D(-10), type="mit", trigger=D(105))}
    touch = run([FLAT, (100, 102, 99, 101), (102, 106, 101, 104), FLAT], plan)
    assert prices(touch)[1] == ("sell", D(10), D(105))
    gap = run([FLAT, (100, 102, 99, 101), (107, 108, 106, 107), FLAT], plan)
    assert prices(gap)[1] == ("sell", D(10), D(107))


def test_stop_limit_that_gaps_below_its_limit_rests_and_fills_later_at_the_limit():
    rows = [FLAT, (100, 102, 99, 101), (92, 93, 90, 91), (93, 96, 92, 95), (95, 96, 94, 95)]
    plan = {
        0: buy(),
        1: lambda ctx: ctx.order(A, D(-10), type="stop_limit", trigger=D(95), limit=D(94)),
    }
    result = run(rows, plan)
    assert prices(result)[1:] == [("sell", D(10), D(94))]
    assert result.fills[1].ts_ns == to_ns(START + timedelta(days=4))  # not the gap bar
    assert result.fills[1].liquidity.value == "maker"
    states = [h.status for h in record(result, 2).history]
    assert OrderStatus.TRIGGERED in states and states[-1] is OrderStatus.FILLED


def test_marketable_stop_limit_fills_at_the_trigger_point():
    rows = [FLAT, (100, 102, 99, 101), (97, 98, 93, 94), FLAT]
    plan = {
        0: buy(),
        1: lambda ctx: ctx.order(A, D(-10), type="stop_limit", trigger=D(95), limit=D(94)),
    }
    assert prices(run(rows, plan))[1] == ("sell", D(10), D(95))  # open 97 > 95: not a gap


TRAIL_ROWS = [
    FLAT,
    (100, 102, 99, 101),
    (101, 105, 100, 104),
    (104, 108, 103.5, 107),
    (107, 107.5, 105, 106),
    (106, 106, 105, 105),
]


def trailing_plan(trail, **kw):
    return {
        0: buy(),
        1: lambda ctx: ctx.trailing_stop(A, D(-10), trail, reduce_only=True, **kw),
    }


def test_trailing_level_is_the_running_max_of_completed_highs_minus_an_absolute_offset():
    result = run(TRAIL_ROWS, trailing_plan(D(2)))
    # highest completed high before the trigger bar is 108; 108 - 2 = 106; open 107 is above it
    assert prices(result)[1] == ("sell", D(10), D(106))
    assert record(result, 2).level == D(106)


def test_trailing_level_in_bps_snaps_up_to_the_tick_ladder():
    # extreme 108, 150 bps -> 106.38; on a 0.05 ladder a sell level rounds up to 106.40
    result = run(TRAIL_ROWS, trailing_plan("150bps"), tick="0.05")
    assert prices(result)[1] == ("sell", D(10), D("106.40"))
    unsnapped = run(TRAIL_ROWS, trailing_plan("150bps"))
    assert prices(unsnapped)[1][2] == D("106.38")


def test_trailing_level_in_ticks_and_percent_text():
    # 30 ticks of 0.05 = 1.5: after bar 2 the level is 105 - 1.5 = 103.5, which bar 3 touches
    ticks = run(TRAIL_ROWS, trailing_plan(Trail(TrailKind.TICKS, D(30))), tick="0.05")
    assert prices(ticks)[1][2] == D("103.50")
    percent = run(TRAIL_ROWS, trailing_plan("1.5%"))
    assert prices(percent)[1][2] == D("106.38")


def test_trailing_level_never_loosens_and_uses_completed_bars_only():
    # the trigger bar's own high (110) must not lift the level it is checked against
    rows = [*TRAIL_ROWS[:4], (107, 110, 105, 106)]
    result = run(rows, trailing_plan(D(2)))
    assert prices(result)[1] == ("sell", D(10), D(106))
    # a lower high later does not lower the level either
    rows = [*TRAIL_ROWS[:4], (107, 107.5, 106.5, 107), (107, 107, 105, 106)]
    assert prices(run(rows, trailing_plan(D(2))))[1][2] == D(106)


def test_trailing_buy_stop_follows_the_lowest_completed_low_up():
    rows = [FLAT, (100, 101, 98, 99), (99, 100, 96, 97), (97, 99, 95, 98), FLAT]
    plan = {0: buy(-10), 1: lambda ctx: ctx.trailing_stop(A, D(10), D(2), reduce_only=True)}
    result = run(rows, plan)
    assert prices(result)[1] == ("buy", D(10), D(98))  # lowest low 96 + 2


def test_trailing_activation_price_delays_trailing():
    rows = [FLAT, (100, 102, 99, 101), (101, 103, 90, 95), (95, 96, 94, 95)]
    inactive = run(rows, trailing_plan(D(2), activation=D(105)))
    assert len(inactive.fills) == 1  # never activated: the drop to 90 did not trigger it
    active = run(TRAIL_ROWS, trailing_plan(D(2), activation=D(105)))
    assert prices(active)[1] == ("sell", D(10), D(106))  # started at 105, then 108 - 2


def test_trailing_stop_limit_places_the_limit_beyond_the_level():
    rows = [*TRAIL_ROWS[:4], (107, 107.5, 105, 106), (104, 105, 103, 104)]
    plan = {
        0: buy(),
        1: lambda ctx: ctx.trailing_stop(A, D(-10), D(2), limit_offset=D(1), reduce_only=True),
    }
    result = run(rows, plan)
    # level 106, limit 105; marketable at the trigger point (the level, open 107 is above it)
    assert prices(result)[1] == ("sell", D(10), D(106))
    assert record(result, 2).order.type is OrderType.TRAILING_STOP_LIMIT


# --------------------------------------------------------------------------- brackets


def bracket_plan(**kw):
    return {0: lambda ctx: ctx.bracket(A, D(10), stop=D(95), target=D(105), **kw)}


def exit_of(result):
    sells = [f for f in result.fills if f.side is Side.SELL]
    assert len(sells) == 1
    tag = next(r.order.tag for r in result.orders if r.order.id == sells[0].order_id)
    return tag, sells[0].price


ALL = ("pessimistic", "ohlc", "olhc", "nearest")


@pytest.mark.parametrize(
    ("bar", "expected"),
    [
        # both levels inside the range: the policy decides
        (
            (100, 106, 94, 100),
            {
                "pessimistic": ("stop", 95),
                "ohlc": ("target", 105),
                "olhc": ("stop", 95),
                "nearest": ("target", 105),
            },
        ),
        (
            (100, 105.5, 90, 100),
            {
                "pessimistic": ("stop", 95),
                "ohlc": ("target", 105),
                "olhc": ("stop", 95),
                "nearest": ("target", 105),
            },
        ),
        (
            (100, 110, 94.5, 100),
            {
                "pessimistic": ("stop", 95),
                "ohlc": ("target", 105),
                "olhc": ("stop", 95),
                "nearest": ("stop", 95),
            },
        ),
        # the open already crossed the target: it fills at the open under every policy
        ((106, 107, 94, 100), {p: ("target", 106) for p in ALL}),
        # the open already crossed the stop
        ((94, 96, 90, 92), {p: ("stop", 94) for p in ALL}),
    ],
)
def test_bracket_with_both_exits_in_one_bar_resolves_per_policy(bar, expected):
    rows = [FLAT, (100, 101, 99, 100), bar, FLAT]
    for policy, (tag, price) in expected.items():
        result = run(rows, bracket_plan(), intrabar=policy)
        assert exit_of(result) == (tag, D(str(price))), policy
        other = "target" if tag == "stop" else "stop"
        sibling = next(r for r in result.orders if r.order.tag == other)
        assert sibling.status is OrderStatus.CANCELLED


def test_pessimistic_never_beats_ohlc_on_the_same_path():
    rows = [FLAT, (100, 101, 99, 100), (100, 106, 94, 100), FLAT]
    pess = run(rows, bracket_plan(), intrabar="pessimistic")
    ohlc = run(rows, bracket_plan(), intrabar="ohlc")
    assert pess.equity[-1] <= ohlc.equity[-1]


def test_bracket_exits_are_first_eligible_the_bar_after_the_entry_fills():
    # the entry fills on bar 1 at 100; bar 1's own range (low 90) must not trigger the stop
    rows = [FLAT, (100, 106, 90, 100), (100, 101, 99, 100), (100, 101, 99, 100)]
    result = run(rows, bracket_plan())
    assert len(result.fills) == 1
    entry, stop, target = result.orders
    assert [h.status for h in stop.history][:3] == [
        OrderStatus.SUBMITTED,
        OrderStatus.HELD,
        OrderStatus.RELEASED,
    ]
    released = next(h for h in stop.history if h.status is OrderStatus.RELEASED)
    assert released.ts_ns == to_ns(START + timedelta(days=2))
    assert entry.status is OrderStatus.FILLED and target.order.reduce_only


def test_bracket_time_stop_exits_at_the_open_n_bars_after_entry():
    rows = [
        FLAT,
        (100, 101, 99, 100),
        (101, 102, 100, 101),
        (102, 103, 101, 102),
        (103, 104, 102, 103),
        (104, 105, 103, 104),
    ]
    plan = {0: lambda ctx: ctx.bracket(A, D(10), stop=D(90), target=D(120), time_stop_bars=3)}
    result = run(rows, plan)
    sell = result.fills[1]
    # the entry fills on bar 1; three bars later (bar 4) the position leaves at that bar's open
    assert (sell.side, sell.price, sell.ts_ns) == (
        Side.SELL,
        D(103),
        to_ns(START + timedelta(days=5)),
    )


def test_bracket_validation_and_limit_entry():
    rows = [FLAT, (100, 101, 99, 100), (100, 101, 99, 100)]
    with pytest.raises(ValueError, match="stop must be below"):
        run(rows, {0: lambda ctx: ctx.bracket(A, D(10), stop=D(101), target=D(110))})
    with pytest.raises(ValueError, match="at least one"):
        run(rows, {0: lambda ctx: ctx.bracket(A, D(10))})
    plan = {0: lambda ctx: ctx.bracket(A, D(10), entry=D(99), stop=D(95), target=D(105))}
    result = run([FLAT, (100, 101, 98.5, 100), (100, 106, 99.5, 100)], plan)
    assert prices(result) == [("buy", D(10), D(99)), ("sell", D(10), D(105))]


# --------------------------------------------------------------------------- OCO / OUO / OTO

PARTIAL_ROWS = [
    (100, 101, 99, 100, 100_000),
    (100, 101, 99, 100, 100_000),
    (100, 101, 94, 96, 1_000),
    (96, 97, 90, 92, 1_000),
]


def two_exits(link):
    def place(ctx):
        stop = ctx.stop(A, D(-500), D(95), reduce_only=True)
        target = ctx.order(A, D(-500), limit=D(110), reduce_only=True)
        getattr(ctx, link)(stop, target)

    return {0: buy(500), 1: place}


def test_oco_cancels_the_sibling_when_the_other_fills_even_partially():
    result = run(PARTIAL_ROWS, two_exits("oco"), max_participation=D("0.1"))
    assert [(f.quantity, f.price) for f in result.fills[1:]] == [(D(100), D(95)), (D(100), D(96))]
    stop, target = record(result, 2), record(result, 3)
    assert stop.status is OrderStatus.PARTIALLY_FILLED and stop.filled_quantity == 200
    assert target.status is OrderStatus.CANCELLED and "OCO" in target.reason


def test_ouo_reduces_the_sibling_by_each_partial_fill():
    result = run(PARTIAL_ROWS, two_exits("ouo"), max_participation=D("0.1"))
    target = record(result, 3)
    assert target.status is not OrderStatus.CANCELLED
    assert target.order.quantity == 300  # 500 - 100 - 100
    assert record(result, 2).filled_quantity == 200


def test_ouo_sibling_is_cancelled_when_reduced_to_zero():
    rows = [(100, 101, 99, 100), (100, 101, 99, 100), (100, 101, 94, 96), (96, 97, 90, 92)]
    result = run(rows, two_exits("ouo"))
    assert record(result, 2).status is OrderStatus.FILLED
    target = record(result, 3)
    assert target.status is OrderStatus.CANCELLED and "reduced to zero" in target.reason


def test_oto_children_wait_for_the_full_parent_fill_and_are_sized_to_it():
    rows = [(100, 101, 99, 100, 2_000)] * 5
    plan = {0: lambda ctx: ctx.bracket(A, D(500), stop=D(90), target=D(120))}
    result = run(rows, plan, max_participation=D("0.1"))  # 200 shares per bar
    assert [f.quantity for f in result.fills] == [200, 200, 100]
    stop = record(result, 2)
    released = next(h for h in stop.history if h.status is OrderStatus.RELEASED)
    assert released.ts_ns == result.fills[-1].ts_ns  # only when the third fill completed it
    assert stop.order.quantity == 500
    assert any("filled up to 400" in w and "on_partial" in w for w in result.warnings)


def test_oto_release_on_partial_sizes_children_to_the_filled_quantity():
    rows = [(100, 101, 99, 100, 2_000)] * 5
    plan = {0: lambda ctx: ctx.bracket(A, D(500), stop=D(90), target=D(120), release="on_partial")}
    result = run(rows, plan, max_participation=D("0.1"))
    stop = record(result, 2)
    released = next(h for h in stop.history if h.status is OrderStatus.RELEASED)
    assert released.ts_ns == result.fills[0].ts_ns and "sized to 200" in released.reason
    assert stop.order.quantity == 500  # grew with the parent's fills: 200, 400, 500
    assert not any("exits were held" in w for w in result.warnings)
    sizes = [h.reason for h in stop.history if "sized to" in h.reason]
    assert any("sized to 400" in r for r in sizes) and any("sized to 500" in r for r in sizes)


def test_volume_warning_counts_bars_not_orders_and_excludes_rejections():
    rows = [(*FLAT, 100)] * 3
    steps = {
        0: lambda c: [c.order(A, D(n)) for n in (100, 10, 10)],
        1: lambda c: c.order(A, D(50_000)),
    }
    result = run(rows, steps)
    assert [f.quantity for f in result.fills] == [100, 10, 10]
    assert sum("exceeded reported bar volume (A: 1)" in w for w in result.warnings) == 1
    capped = run(rows, steps, max_participation=D(1))
    assert not any("exceeded reported bar volume" in w for w in capped.warnings)


def test_children_of_a_parent_that_never_fills_are_cancelled():
    rows = [FLAT, (100, 101, 99.5, 100), (100, 101, 99.5, 100)]
    plan = {
        0: lambda ctx: ctx.bracket(A, D(10), entry=D(90), stop=D(85), target=D(110)),
        1: lambda ctx: ctx.cancel(1),
    }
    result = run(rows, plan)
    assert not result.fills
    for order_id in (2, 3):
        rec = record(result, order_id)
        assert rec.status is OrderStatus.CANCELLED and "parent 1" in rec.reason


def test_children_of_a_rejected_parent_are_cancelled():
    rows = [FLAT, FLAT, FLAT]
    plan = {0: lambda ctx: ctx.bracket(A, D(10), stop=D(95), target=D(105))}
    inst = {A: Instrument(A, currency="VND", tick_size=D(10), lot_size=D(1))}
    rows = [(25_000, 25_000, 25_000, 25_000)] * 3
    # an entry limit above the day's ceiling is refused by the venue at its first bar
    plan = {
        0: lambda ctx: ctx.bracket(A, D(100), entry=D(30_000), stop=D(24_000), target=D(31_000))
    }
    result = run_backtest(
        MarketData.from_bars(vn_bars(rows, NOV9)),
        inst,
        Scripted(plan),
        BacktestConfig(
            initial_cash=D(10**9), base_currency="VND", markets={A: markets.get_market("vn.hose")}
        ),
    )
    assert record(result, 1).status is OrderStatus.REJECTED
    for i in (2, 3):
        assert record(result, i).status is OrderStatus.CANCELLED
        assert "parent 1 rejected" in record(result, i).reason


def test_a_parent_that_ends_partly_filled_releases_children_for_the_filled_part():
    rows = [(100, 101, 99, 100, 2_000)] * 4
    plan = {
        0: lambda ctx: ctx.bracket(A, D(500), stop=D(90), target=D(120)),
        2: lambda ctx: ctx.cancel(1),
    }
    result = run(rows, plan, max_participation=D("0.1"))
    assert sum(f.quantity for f in result.fills) == 400
    assert record(result, 2).order.quantity == 400


def test_exit_children_never_exceed_the_open_position():
    rows = [FLAT, (100, 101, 99, 100), (100, 101, 94, 96), (96, 97, 94, 95)]
    plan = {
        0: buy(10),
        1: lambda ctx: (
            ctx.stop(A, D(-10), D(95), reduce_only=True),
            ctx.stop(A, D(-10), D(96), reduce_only=True),
        ),
    }
    result = run(rows, plan)
    sold = sum(f.quantity for f in result.fills if f.side is Side.SELL)
    assert sold == 10  # two full-size exits, one position: the second finds nothing to reduce
    assert any("reduce-only" in r.reason for r in result.orders)
    assert flat(result)


# --------------------------------------------------------------------------- GTD / modify


def test_gtd_order_expires_at_the_exact_timestamp_and_trades_up_to_it():
    rows = [FLAT, FLAT, FLAT, (95, 96, 89, 90), FLAT]
    expire_early = to_ns(START + timedelta(days=3))  # the close of bar 2
    expire_on_bar3 = to_ns(START + timedelta(days=4))  # the close of bar 3
    plan = {
        0: lambda ctx: (
            ctx.order(A, D(5), limit=D(90), tif="gtd", expire=expire_early),
            ctx.order(A, D(5), limit=D(90), tif=TimeInForce.GTD, expire=expire_on_bar3),
        )
    }
    result = run(rows, plan)
    early, late = record(result, 1), record(result, 2)
    assert early.status is OrderStatus.EXPIRED and early.filled_quantity == 0
    assert early.history[-1].ts_ns == expire_early  # stamped with the expiry, not the next bar
    assert str(expire_early) in early.reason
    assert late.status is OrderStatus.FILLED  # the bar closing at the expiry still trades
    assert result.fills[0].price == D(90)


def test_gtd_needs_an_expiry_and_expiry_needs_gtd():
    with pytest.raises(ValueError, match="needs expire"):
        run([FLAT, FLAT], {0: lambda ctx: ctx.order(A, D(1), limit=D(90), tif="gtd")})
    with pytest.raises(ValueError, match="requires time in force gtd"):
        Order(1, A, Side.BUY, D(1), OrderType.MARKET, expire_ts_ns=5)
    implied = run([FLAT, FLAT], {0: lambda ctx: ctx.order(A, D(1), limit=D(90), expire=10**30)})
    assert implied.orders[0].order.tif is TimeInForce.GTD


def test_modify_reprices_a_resting_order_and_records_it():
    rows = [FLAT, (100, 101, 95, 98), (98, 99, 95.5, 97), FLAT]
    plan = {
        0: lambda ctx: ctx.order(A, D(10), limit=D(90)),
        1: lambda ctx: ctx.modify(1, price=D(96), quantity=D(8)),
    }
    result = run(rows, plan)
    assert prices(result) == [("buy", D(8), D(96))]
    rec = record(result, 1)
    assert rec.order.limit_price == D(96) and rec.order.quantity == 8
    assert any("modified" in h.reason and "priority" in h.reason for h in rec.history)


def test_modify_loses_queue_priority():
    rows = [
        (100, 101, 99, 100, 1_000),
        (100, 101, 99, 100, 1_000),
        (100, 101, 94, 98, 1_000),
    ]

    def two(ctx):
        ctx.order(A, D(100), limit=D(95))
        ctx.order(A, D(100), limit=D(95))

    control = run(rows, {0: two}, max_participation=D("0.1"))
    assert [f.order_id for f in control.fills] == [1]  # first come, first served
    plan = {0: two, 1: lambda ctx: ctx.modify(1, price=D(95))}
    moved = run(rows, plan, max_participation=D("0.1"))
    assert [f.order_id for f in moved.fills] == [2]  # the amended order went to the back


def test_modify_is_refused_with_a_recorded_reason():
    rows = [FLAT, FLAT, FLAT]
    plan = {
        0: lambda ctx: ctx.stop(A, D(-5), D(90)),
        1: lambda ctx: (ctx.modify(1, price=D(89)), ctx.modify(1, quantity=D(5)), ctx.modify(99)),
    }
    rec = record(run(rows, plan), 1)
    assert [h.reason for h in rec.history if "rejected" in h.reason] == [
        "modify rejected: a stop order has no limit price"
    ]


def test_modify_trigger_moves_a_pending_stop():
    rows = [FLAT, (100, 102, 99, 101), (101, 102, 97, 98), (98, 99, 93, 94)]
    plan = {
        0: buy(),
        1: lambda ctx: ctx.stop(A, D(-10), D(90), reduce_only=True),
        2: lambda ctx: ctx.modify(2, trigger=D(95)),
    }
    result = run(rows, plan)
    assert prices(result)[1] == ("sell", D(10), D(95))  # not 90: the amended trigger fired


# --------------------------------------------------------------------------- flags and order types


def test_post_only_limit_that_would_take_liquidity_is_refused():
    rows = [FLAT, FLAT, (100, 101, 98, 100)]
    refused = run(rows, {0: lambda ctx: ctx.order(A, D(1), limit=D(101), post_only=True)})
    assert record(refused, 1).status is OrderStatus.REJECTED
    assert "post-only" in record(refused, 1).reason
    rests = run(rows, {0: lambda ctx: ctx.order(A, D(1), limit=D(99), post_only=True)})
    assert prices(rests) == [("buy", D(1), D(99))]
    assert rests.fills[0].liquidity.value == "maker"


def test_reduce_only_never_opens_or_flips_a_position():
    rows = [FLAT, FLAT, FLAT]
    none = run(rows, {0: lambda ctx: ctx.order(A, D(-5), limit=D(100), reduce_only=True)})
    assert record(none, 1).status is OrderStatus.CANCELLED and not none.fills
    plan = {0: buy(5), 1: lambda ctx: ctx.order(A, D(-10), reduce_only=True)}
    capped = run(rows, plan)
    assert prices(capped)[1] == ("sell", D(5), D(100))
    assert flat(capped)


# --------------------------------------------------------------------------- sizing


def test_order_target_risk_sizes_a_position_by_the_risk_budget():
    rows = [FLAT, FLAT, FLAT]
    result = run(rows, {0: lambda ctx: ctx.order_target_risk(A, 0.01, D(2))})
    assert prices(result) == [("buy", D(5000), D(100))]  # 1% of 1,000,000 / 2 per share
    short = run(rows, {0: lambda ctx: ctx.order_target_risk(A, -0.01, D(2))})
    assert prices(short) == [("sell", D(5000), D(100))]
    with pytest.raises(ValueError, match="stop_distance"):
        run(rows, {0: lambda ctx: ctx.order_target_risk(A, 0.01, D(0))})


def test_order_exclusive_replaces_open_orders_and_the_position():
    rows = [FLAT, FLAT, FLAT, FLAT]
    plan = {
        0: lambda ctx: (ctx.order(A, D(5), limit=D(50)), buy(10)(ctx)),
        2: lambda ctx: ctx.order_exclusive(A, D(-4)),
    }
    result = run(rows, plan)
    assert record(result, 1).status is OrderStatus.CANCELLED  # the stale limit is gone
    assert result.final_positions[0].quantity == -4


# --------------------------------------------------------------------------- VN realities


def vn_bars(rows, first: date, symbol=A) -> list[Bar]:
    out, day_ = [], first
    for row in rows:
        while day_.weekday() >= 5:
            day_ += timedelta(days=1)
        o, h, low, c = row[:4]
        v = row[4] if len(row) > 4 else 10**6
        ts = to_ns(datetime.combine(day_, time(0), tzinfo=UTC))
        out.append(Bar(symbol, ts, D(o), D(h), D(low), D(c), D(v)))
        day_ += timedelta(days=1)
    return out


def run_vn(bars, plan, rules, on_fill=None, **config) -> BacktestResult:
    inst = {A: Instrument(A, currency="VND", tick_size=D(10), lot_size=D(100))}
    return run_backtest(
        MarketData.from_bars(bars),
        inst,
        Scripted(plan, on_fill),
        BacktestConfig(initial_cash=D(10**9), base_currency="VND", markets={A: rules}, **config),
    )


HOSE = markets.get_market("vn.hose")
NOV9 = date(2026, 11, 9)


def day(ts_ns: int) -> int:
    return datetime.fromtimestamp(ts_ns / 1e9, UTC).day


def protect(price):
    def hook(ctx, fill, i):
        if fill.side is Side.BUY:
            ctx.stop(A, -fill.quantity, D(price), reduce_only=True)

    return hook


def test_market_to_limit_fills_at_the_open_then_rests_the_remainder_one_tick_past_it():
    rows = [
        (25_000, 25_000, 25_000, 25_000, 5_000),
        (25_000, 25_100, 24_900, 25_050, 5_000),
        (25_100, 25_200, 24_950, 25_000, 5_000),
        (25_000, 25_100, 24_900, 25_000, 5_000),
    ]
    result = run_vn(
        vn_bars(rows, NOV9),
        {0: lambda ctx: ctx.order(A, D(1000), type="mtl")},
        HOSE,
        max_participation=D("0.1"),
    )
    assert [(f.quantity, f.price, f.liquidity.value) for f in result.fills] == [
        (D(500), D(25_000), "taker"),  # the open of the first eligible bar
        (D(500), D(25_050), "maker"),  # the rest is a limit one tick above, trades when reached
    ]
    rec = record(result, 1)
    assert rec.order.type is OrderType.MTL and rec.status is OrderStatus.FILLED
    assert any("market-to-limit remainder rests at 25050" in h.reason for h in rec.history)


@pytest.mark.parametrize(
    ("market", "prices", "side", "rest"),
    [
        ("vn.hose", (50_000, 50_000), 1, 50_100),  # a buy steps up in the tick above the bound
        ("vn.hose", (50_000, 50_000), -1, 49_950),  # a sell steps down in the tick below it
        ("vn.hose", (25_000, 26_750), 1, 26_750),  # at the ceiling: no price above it
        ("vn.hose", (25_000, 23_250), -1, 23_250),  # at the floor
        ("vn.hnx", (25_000, 25_000), 1, 25_100),
    ],
)
def test_the_market_to_limit_remainder_follows_the_venue_rule(market, prices, side, rest):
    reference, traded = prices
    rows = [(reference,) * 4 + (5_000,)] * 4 + [(traded, traded, traded - 50, traded, 5_000)]
    if side < 0:
        rows[-1] = (traded, traded + 50, traded, traded, 5_000)
    rules = markets.get_market(market)
    plan = {0: lambda ctx: ctx.order(A, D(1000)), 3: lambda ctx: ctx.order(A, D(-1000), type="mtl")}
    if side > 0:
        plan = {3: lambda ctx: ctx.order(A, D(1000), type="mtl")}
    result = run_vn(vn_bars(rows, NOV9), plan, rules, type_participation={"mtl": D("0.1")})
    rec = result.orders[-1]
    rests = [h.reason for h in rec.history if "remainder rests" in h.reason]
    assert [f.price for f in result.fills if f.order_id == rec.order.id] == [D(traded)]
    assert rests == [f"market-to-limit remainder rests at {rest}"]


def test_before_krx_the_hose_market_order_remainder_rests_at_its_last_price():
    book = markets.get_rulebook("vn.hose")
    before, after = (book.at(day).rules for day in (date(2025, 5, 4), date(2025, 5, 5)))
    assert (before.mtl_rest_ticks, after.mtl_rest_ticks) == (0, 1)
    assert before.mtl_rest_price(Side.BUY, D(25_000), None) == D(25_000)
    assert after.mtl_rest_price(Side.BUY, D(25_000), None) == D(25_050)
    band = (D(9_300), D(10_700))  # an ordinary day; the fills below come from a wider one
    assert after.mtl_rest_price(Side.BUY, D(10_700), band) == D(10_700)
    assert after.mtl_rest_price(Side.SELL, D(9_300), band) == D(9_300)
    assert after.mtl_rest_price(Side.BUY, D(11_500), band) == D(11_500)
    assert after.mtl_rest_price(Side.SELL, D(8_600), band) == D(8_600)


def test_mok_and_mak_follow_fok_and_ioc_and_must_be_listed_by_the_venue():
    hnx = markets.get_market("vn.hnx")
    bars = vn_bars([(25_000, 25_000, 25_000, 25_000, 5_000)] * 3, NOV9)
    cap = {"max_participation": D("0.1")}
    mok = run_vn(bars, {0: lambda ctx: ctx.order(A, D(1000), type="mok")}, hnx, **cap)
    assert not mok.fills and "fok" in record(mok, 1).reason
    mak = run_vn(bars, {0: lambda ctx: ctx.order(A, D(1000), type="mak")}, hnx, **cap)
    assert [f.quantity for f in mak.fills] == [500] and "ioc" in record(mak, 1).reason
    refused = run_vn(bars, {0: lambda ctx: ctx.order(A, D(1000), type="mok")}, HOSE)
    assert record(refused, 1).status is OrderStatus.REJECTED
    assert record(refused, 1).reason == "order type 'MOK' is not supported by vn.hose"


def test_a_stop_on_unsettled_shares_waits_for_settlement_instead_of_being_rejected():
    rows = [
        (25_000, 25_000, 25_000, 25_000),
        (25_000, 25_100, 24_900, 25_000),  # Nov 10: the buy fills at the open
        (24_000, 24_100, 23_900, 24_000),  # Nov 11: gaps through the stop; shares unsettled
        (23_800, 23_900, 23_700, 23_800),  # Nov 12: T+2 reached
        (23_800, 23_900, 23_700, 23_800),
    ]
    result = run_vn(
        vn_bars(rows, NOV9),
        {0: lambda ctx: ctx.order(A, D(600))},
        HOSE,
        on_fill=protect(24_500),
    )
    assert [(f.side.value, f.price, day(f.ts_ns)) for f in result.fills] == [
        ("buy", D(25_000), 10),
        ("sell", D(23_800), 12),  # not Nov 11, and at the Nov 12 open
    ]
    stop = record(result, 2)
    assert stop.status is OrderStatus.FILLED
    stamps = [(h.status, day(h.ts_ns)) for h in stop.history]
    assert (OrderStatus.TRIGGERED, 11) in stamps and (OrderStatus.RELEASED, 11) in stamps
    assert stamps[-1] == (OrderStatus.FILLED, 12)
    assert any("waited for settlement" in w for w in result.warnings)
    assert not any("rejected" in w for w in result.warnings)


def test_a_stop_triggered_on_a_floor_locked_bar_fills_nothing_until_the_lock_lifts():
    flat = (25_000, 25_100, 24_900, 25_000)
    rows = [
        (25_000, 25_000, 25_000, 25_000),
        flat,  # Nov 10: buy fills
        flat,
        flat,  # Nov 12: settled; the stop is placed on this bar's close
        (23_250, 23_250, 23_250, 23_250),  # Nov 13: locked at the floor (25,000 - 7%)
        (23_400, 23_500, 23_300, 23_400),  # Nov 16: lock lifted
    ]
    plan = {0: lambda ctx: ctx.order(A, D(600)), 3: lambda ctx: ctx.stop(A, D(-600), D(24_000))}
    result = run_vn(vn_bars(rows, NOV9), plan, HOSE)
    assert [(f.side.value, f.price, day(f.ts_ns)) for f in result.fills] == [
        ("buy", D(25_000), 10),
        ("sell", D(23_400), 16),
    ]
    stop = record(result, 2)
    assert (OrderStatus.TRIGGERED, 13) in [(h.status, day(h.ts_ns)) for h in stop.history]


def test_a_trigger_or_limit_outside_the_price_band_is_rejected_with_the_venue_reason():
    rows = [(25_000, 25_000, 25_000, 25_000)] * 3
    bars = vn_bars(rows, NOV9)
    above = run_vn(bars, {0: lambda ctx: ctx.stop(A, D(100), D(27_000))}, HOSE)
    rec = record(above, 1)
    assert rec.status is OrderStatus.REJECTED
    assert rec.reason == "trigger price 27000 is outside the daily band [23250, 26750]"

    def stop_limit(ctx):
        return ctx.order(A, D(100), type="stop_limit", trigger=D(26_000), limit=D(27_000))

    limit = run_vn(bars, {0: stop_limit}, HOSE)
    assert record(limit, 1).reason == "price 27000 is outside the daily band [23250, 26750]"


def stop_scenario(**config):
    flat = (25_000, 25_100, 24_900, 25_000)
    rows = [
        (25_000, 25_000, 25_000, 25_000),
        flat,
        flat,
        flat,  # Nov 12: settled, stop placed
        (24_000, 24_100, 23_900, 24_000),  # Nov 13: gaps through 24,500
        (23_900, 24_000, 23_800, 23_900),
        (23_800, 23_900, 23_700, 23_800),
    ]
    plan = {0: lambda ctx: ctx.order(A, D(600)), 3: lambda ctx: ctx.stop(A, D(-600), D(24_500))}
    return run_vn(vn_bars(rows, NOV9), plan, HOSE, **config)


def test_emulated_stop_is_recorded_released_and_filled_at_the_trigger_bar_by_default():
    result = stop_scenario()
    rec = record(result, 2)
    assert rec.emulated and rec.status is OrderStatus.FILLED
    assert [h.status for h in rec.history] == [
        OrderStatus.SUBMITTED,
        OrderStatus.EMULATED,
        OrderStatus.TRIGGERED,
        OrderStatus.RELEASED,
        OrderStatus.FILLED,
    ]
    assert "released as MTL" in rec.history[3].reason  # HOSE lists MTL for market-type orders
    assert (result.fills[1].price, day(result.fills[1].ts_ns)) == (D(24_000), 13)


@pytest.mark.parametrize(("latency", "price", "fill_day"), [(1, 23_900, 16), (2, 23_800, 17)])
def test_stop_latency_delays_the_release_of_an_emulated_stop(latency, price, fill_day):
    result = stop_scenario(stop_latency_bars=latency)
    assert (result.fills[1].price, day(result.fills[1].ts_ns)) == (D(price), fill_day)
    history = record(result, 2).history
    triggered = next(h for h in history if h.status is OrderStatus.TRIGGERED)
    released = next(h for h in history if h.status is OrderStatus.RELEASED)
    assert day(triggered.ts_ns) == 13 and day(released.ts_ns) == fill_day


def test_emulation_can_be_switched_off_and_unruled_symbols_are_native():
    result = stop_scenario(emulate_conditional=False)
    rec = record(result, 2)
    assert rec.status is OrderStatus.REJECTED
    assert rec.reason == "order type 'STOP' is not supported by vn.hose"
    native = run(
        [FLAT, (100, 102, 99, 101), (92, 93, 90, 91)],
        {0: buy(), 1: lambda ctx: ctx.stop(A, D(-10), D(95))},
    )
    assert not record(native, 2).emulated
    assert OrderStatus.EMULATED not in [h.status for h in record(native, 2).history]


def test_corporate_action_cancels_resting_conditional_orders():
    from vietquant.data.corporate import ActionType, CorporateAction

    rows = [FLAT, FLAT, FLAT, FLAT]
    plan = {0: lambda ctx: ctx.stop(A, D(-5), D(50))}
    action = CorporateAction(A, date(2025, 1, 3), ActionType.SPLIT, D(2))
    result = run(rows, plan, corporate_actions=(action,))
    assert record(result, 1).status is OrderStatus.CANCELLED
    assert "ex-date" in record(result, 1).reason


# --------------------------------------------------------------------------- records and tables


def test_records_and_tables_expose_trigger_trail_history_and_reasons():
    result = run(TRAIL_ROWS, trailing_plan(D(2)))
    payload = result.to_dict()["orders"]
    assert "history" not in payload[0]  # plain orders keep their historical keys
    trailing = payload[1]
    assert trailing["type"] == "trailing_stop" and trailing["level"] == "106"
    assert trailing["trail"] == {
        "kind": "price",
        "offset": "2",
        "activation": None,
        "limit_offset": "0",
    }
    assert [h["status"] for h in trailing["history"]][-2:] == ["triggered", "filled"]
    from vietquant.backtest.tables import result_tables

    table = result_tables(result, {A: Instrument(A)})["orders"]
    assert table["trail_kind"][1] == "price" and table["level"][1] == D(106)
    assert table["reduce_only"][1] is True and "triggered" in table["history"][1]


def test_order_validation_rejects_inconsistent_specs():
    with pytest.raises(ValueError, match="require trigger_price"):
        Order(1, A, Side.SELL, D(1), OrderType.STOP)
    with pytest.raises(ValueError, match="must not carry trigger_price"):
        Order(1, A, Side.SELL, D(1), OrderType.LIMIT, D(5), trigger_price=D(4))
    with pytest.raises(ValueError, match="require limit_price"):
        Order(1, A, Side.SELL, D(1), OrderType.STOP_LIMIT, trigger_price=D(4))
    with pytest.raises(ValueError, match="require trail"):
        Order(1, A, Side.SELL, D(1), OrderType.TRAILING_STOP)
    with pytest.raises(ValueError, match="post_only"):
        Order(1, A, Side.SELL, D(1), OrderType.MARKET, post_only=True)
    with pytest.raises(ValueError, match="kind"):
        Trail("furlongs", D(1))
    # every pre-existing construction still works
    assert Order(1, A, Side.BUY, D(1)).type is OrderType.MARKET
    assert Order(1, A, Side.BUY, D(1), OrderType.LIMIT, D(5), TimeInForce.DAY, 7, "x").tag == "x"


def test_context_errors_for_conditional_arguments():
    rows = [FLAT, FLAT]
    with pytest.raises(ValueError, match="require trigger_price"):
        run(rows, {0: lambda ctx: ctx.order(A, D(1), type="stop")})
    with pytest.raises(ValueError, match="require trail"):
        run(rows, {0: lambda ctx: ctx.order(A, D(1), type="trailing_stop")})
    with pytest.raises(ValueError, match="expire"):
        run(rows, {0: lambda ctx: ctx.order(A, D(1), limit=D(90), expire="soon")})
    with pytest.raises(ValueError, match="at least two"):
        run(rows, {0: lambda ctx: ctx.oco(ctx.order(A, D(1), limit=D(90)))})
    assert ContingencyKind("oco") is ContingencyKind.OCO
