"""Limit-fill policies, volume profile, participation caps and slip types (independent oracles)."""

from __future__ import annotations

import itertools
import math
import random
from decimal import Decimal

import pytest

from vietquant.backtest.execution import (
    BarExecutionModel,
    FixedBpsSlippage,
    TouchFill,
    VolumeProfile,
    build_fill,
)
from vietquant.core.domain import (
    Bar,
    Instrument,
    Liquidity,
    Order,
    OrderType,
    Side,
    TimeInForce,
)

D = Decimal
INST = Instrument("A", tick_size=D(1))


def bar(o, h, low, c, v=1000, ts=1) -> Bar:
    return Bar("A", ts, D(o), D(h), D(low), D(c), D(v))


def limit_order(side: Side, price, qty=100, oid=1) -> Order:
    return Order(oid, "A", side, D(qty), OrderType.LIMIT, D(price))


def legacy_limit(side: Side, limit: Decimal, b: Bar):
    """The pre-FillRealism rule, restated as an oracle."""
    if side is Side.BUY:
        if b.low > limit:
            return None
        return (b.open, Liquidity.TAKER) if b.open <= limit else (limit, Liquidity.MAKER)
    if b.high < limit:
        return None
    return (b.open, Liquidity.TAKER) if b.open >= limit else (limit, Liquidity.MAKER)


# -- touch == legacy ------------------------------------------------------------------


def test_touch_equals_legacy_rule_on_an_exhaustive_grid():
    model = BarExecutionModel()
    checked = 0
    for low, o, c, high, limit in itertools.product(range(95, 106), repeat=5):
        if not low <= min(o, c) or not max(o, c) <= high:
            continue
        b = bar(o, high, low, c)
        for side in Side:
            fill = model.execute(limit_order(side, limit), D(100), b, INST)
            want = legacy_limit(side, D(limit), b)
            if want is None:
                assert fill is None
            else:
                assert (fill.price, fill.liquidity) == want
                assert fill.quantity == 100
            checked += 1
    assert checked > 1000


# -- through --------------------------------------------------------------------------


def test_through_buy_needs_a_trade_one_tick_below_the_limit():
    model = BarExecutionModel(fill=TouchFill("through"))
    for low, o, limit in itertools.product(range(95, 106), repeat=3):
        if o < low:
            continue
        b = bar(o, 110, low, o)
        fill = model.execute(limit_order(Side.BUY, limit), D(100), b, INST)
        if low > limit - 1:
            assert fill is None  # at most a touch
        else:
            assert fill is not None
            if o <= limit - 1:
                assert (fill.price, fill.liquidity) == (D(o), Liquidity.TAKER)
            else:
                assert (fill.price, fill.liquidity) == (D(limit), Liquidity.MAKER)


def test_through_sell_mirror_and_multiple_ticks_and_ladder():
    b = bar(100, 105, 99, 100)
    sell = limit_order(Side.SELL, 103)
    assert BarExecutionModel(fill=TouchFill("through")).execute(sell, D(100), b, INST)
    assert (
        BarExecutionModel(fill=TouchFill("through", through_ticks=2)).execute(
            limit_order(Side.SELL, 104), D(100), b, INST
        )
        is None
    )
    assert (
        BarExecutionModel(fill=TouchFill("through")).execute(
            limit_order(Side.SELL, 105), D(100), b, INST
        )
        is None
    )  # touched exactly, not through
    # a ladder with 5-wide ticks from 103 up makes "one tick through" five points
    ladder = TouchFill("through", tick=lambda price: D(5) if price >= 103 else D(1))
    model = BarExecutionModel(fill=ladder)
    fill = model.execute(limit_order(Side.BUY, 103), D(100), bar(110, 110, 98, 100), INST)
    assert (fill.price, fill.liquidity) == (D(103), Liquidity.MAKER)
    assert model.execute(limit_order(Side.BUY, 103), D(100), bar(110, 110, 99, 100), INST) is None


def test_through_ladder_blocks_a_one_point_dip():
    ladder = TouchFill("through", tick=lambda price: D(5))
    b = bar(110, 110, 100, 105)  # dips 3 below the 103 limit: less than one 5-tick
    assert (
        BarExecutionModel(fill=ladder).execute(limit_order(Side.BUY, 103), D(100), b, INST) is None
    )


# -- prob -----------------------------------------------------------------------------


def test_prob_fill_rate_is_within_a_binomial_band():
    p, n = 0.3, 4000
    model = BarExecutionModel(fill=TouchFill("prob", p=p, seed=7))
    b = bar(105, 110, 99, 100)
    hits = sum(
        model.execute(limit_order(Side.BUY, 100, oid=i), D(100), b, INST) is not None
        for i in range(1, n + 1)
    )
    assert abs(hits - p * n) < 4 * math.sqrt(n * p * (1 - p))


def test_prob_is_order_independent_and_seeded():
    b = bar(105, 110, 99, 100)
    ids = list(range(1, 200))

    def outcome(seed: int, order: list[int]) -> dict[int, bool]:
        model = BarExecutionModel(fill=TouchFill("prob", p=0.5, seed=seed))
        return {
            i: model.execute(limit_order(Side.BUY, 100, oid=i), D(100), b, INST) is not None
            for i in order
        }

    forward = outcome(3, ids)
    shuffled = ids[:]
    random.Random(1).shuffle(shuffled)
    assert outcome(3, shuffled) == forward
    assert outcome(4, ids) != forward


def test_prob_extremes_and_open_through_fill_always():
    b = bar(105, 110, 99, 100)
    one = BarExecutionModel(fill=TouchFill("prob", p=1.0))
    zero = BarExecutionModel(fill=TouchFill("prob", p=0.0))
    assert all(one.execute(limit_order(Side.BUY, 100, oid=i), D(100), b, INST) for i in range(50))
    assert not any(
        zero.execute(limit_order(Side.BUY, 100, oid=i), D(100), b, INST) for i in range(50)
    )
    gap = bar(98, 110, 97, 100)  # opens below the buy limit: marketable, so certain
    assert zero.execute(limit_order(Side.BUY, 100), D(100), gap, INST).price == D(98)
    # no touch, no fill, whatever p is
    assert one.execute(limit_order(Side.BUY, 90), D(100), b, INST) is None


# -- volume profile -------------------------------------------------------------------


@pytest.mark.parametrize("shape", ["uniform", "triangular", "path"])
def test_volume_profile_conserves_volume_and_covers_the_range(shape):
    rng = random.Random(5)
    profile = VolumeProfile(shape)
    for _ in range(40):
        low = rng.randint(50, 100)
        high = low + rng.randint(0, 30)
        o, c = rng.randint(low, high), rng.randint(low, high)
        volume = D(rng.randint(0, 10**9)) / D(10_000)
        b = Bar("A", 1, D(o), D(high), D(low), D(c), volume)
        levels = profile.distribute(b, INST)
        assert sum(v for _, v in levels) == volume
        assert all(v >= 0 for _, v in levels)
        assert [p for p, _ in levels] == [D(x) for x in range(low, high + 1)]


def test_volume_profile_shapes():
    b = bar(100, 104, 100, 102, v=500)  # five levels
    uniform = VolumeProfile("uniform").distribute(b, INST)
    assert [v for _, v in uniform] == [D(100)] * 5
    tri = dict(VolumeProfile("triangular").distribute(bar(100, 104, 100, 103, v=500), INST))
    assert tri[D(102)] > tri[D(100)] and tri[D(102)] > tri[D(104)]  # typical price (102.33) peaks
    # a path bar O=100 up to H=104: every leg touches its end levels; the up leg O->L->H->C
    path = dict(VolumeProfile("path").distribute(b, INST))
    assert path[D(100)] > path[D(103)]


def test_volume_profile_coarsens_wide_bars_and_validates():
    b = Bar("A", 1, D(100), D(10100), D(100), D(5000), D(10_000))
    levels = VolumeProfile("uniform", max_levels=100).distribute(b, INST)
    assert len(levels) <= 101
    assert sum(v for _, v in levels) == D(10_000)
    with pytest.raises(ValueError):
        VolumeProfile("lognormal")
    with pytest.raises(ValueError):
        VolumeProfile(max_levels=0)


# -- queue ----------------------------------------------------------------------------


def queue_model(**kwargs) -> BarExecutionModel:
    return BarExecutionModel(fill=TouchFill("queue", **kwargs))


def test_queue_fills_only_after_the_queue_ahead_traded():
    # five levels 101..105 with 100 shares each (uniform)
    b = bar(105, 105, 101, 103, v=500)
    # limit 103: 100 at the level, 200 through (101, 102); queue ahead = the level's 100
    fill = queue_model().execute(limit_order(Side.BUY, 103, 1000), D(1000), b, INST)
    assert (fill.quantity, fill.price, fill.liquidity) == (D(200), D(103), Liquidity.MAKER)
    # a shorter queue lets part of the level volume through
    fill = queue_model(queue_ahead=D(40)).execute(
        limit_order(Side.BUY, 103, 1000), D(1000), b, INST
    )
    assert fill.quantity == 260
    fill = queue_model(queue_ahead=D(40), perc=D("0.5")).execute(
        limit_order(Side.BUY, 103, 1000), D(1000), b, INST
    )
    assert fill.quantity == 130


def test_queue_progress_accumulates_across_bars_and_is_idempotent_per_bar():
    model = queue_model(queue_ratio=D("2"))  # twice the level volume ahead
    order = limit_order(Side.BUY, 101, 1000)
    b1 = bar(105, 105, 101, 103, v=500, ts=1)  # level 101 has 100: queue 200 -> 100 left
    assert model.execute(order, D(1000), b1, INST) is None
    assert model.execute(order, D(1000), b1, INST) is None  # quoting the same bar again
    b2 = bar(105, 105, 101, 103, v=500, ts=2)  # 100 more: queue empty, nothing left over
    assert model.execute(order, D(1000), b2, INST) is None
    b3 = bar(105, 105, 101, 103, v=500, ts=3)  # now the full 100 reaches the order
    assert model.execute(order, D(1000), b3, INST).quantity == 100


def test_queue_marketable_open_takes_at_the_open_and_missed_limit_does_not_fill():
    model = queue_model()
    gap = bar(100, 105, 99, 101, v=500)
    fill = model.execute(limit_order(Side.BUY, 102), D(100), gap, INST)
    assert (fill.price, fill.liquidity) == (D(100), Liquidity.TAKER)
    assert model.execute(limit_order(Side.BUY, 90, oid=2), D(100), gap, INST) is None
    assert model.execute(limit_order(Side.SELL, 120, oid=3), D(100), gap, INST) is None


def test_queue_sell_side_mirror():
    b = bar(101, 105, 101, 103, v=500)  # levels 101..105, 100 each
    fill = queue_model().execute(limit_order(Side.SELL, 103, 1000), D(1000), b, INST)
    assert fill.quantity == 200  # 104 and 105 are through; the level's 100 is queued ahead


def test_fok_and_lots_respect_the_policy_cap():
    inst = Instrument("A", tick_size=D(1), lot_size=D(100))
    b = bar(105, 105, 101, 103, v=500)
    fok = Order(1, "A", Side.BUY, D(1000), OrderType.LIMIT, D(103), TimeInForce.FOK)
    assert queue_model().execute(fok, D(1000), b, inst) is None
    ioc = Order(2, "A", Side.BUY, D(1000), OrderType.LIMIT, D(103), TimeInForce.IOC)
    assert queue_model(queue_ahead=D(40), perc=D("0.9")).execute(
        ioc, D(1000), b, inst
    ).quantity == D(200)


# -- participation per type, slip types, auction -------------------------------------


def test_type_participation_overrides_the_default_per_order_type():
    model = BarExecutionModel(
        max_participation=D("0.5"), type_participation={"market": D("0.1"), "limit": D("0.25")}
    )
    b = bar(100, 105, 95, 100, v=1000)
    market = Order(1, "A", Side.BUY, D(1000), OrderType.MARKET)
    assert model.execute(market, D(1000), b, INST).quantity == 100
    assert model.execute(limit_order(Side.BUY, 100, 1000), D(1000), b, INST).quantity == 250
    ato = Order(3, "A", Side.BUY, D(1000), OrderType.AT_OPEN)
    assert model.execute(ato, D(1000), b, INST).quantity == 500  # falls back to the default
    # shared volume: the market order already took 100
    assert model.execute(market, D(1000), b, INST, D(60)).quantity == 40
    with pytest.raises(ValueError):
        BarExecutionModel(type_participation={"bogus": D("0.1")})
    with pytest.raises(ValueError):
        BarExecutionModel(type_participation={"market": D(0)})


def test_slip_types_limit_which_orders_slip():
    slip = FixedBpsSlippage(D(100))  # 1%
    b = bar(1000, 1100, 900, 1000, v=1000)
    kinds = {
        "market": OrderType.MARKET,
        "at_open": OrderType.AT_OPEN,
        "at_close": OrderType.AT_CLOSE,
    }
    inst = Instrument("A", tick_size=D("0.01"))
    everything = BarExecutionModel(slippage=slip)
    only_market = BarExecutionModel(slippage=slip, slip_types=["market"])
    for name, kind in kinds.items():
        order = Order(1, "A", Side.BUY, D(10), kind)
        assert everything.execute(order, D(10), b, inst).price == D(1010)
        want = D(1010) if name == "market" else D(1000)
        assert only_market.execute(order, D(10), b, inst).price == want
    with pytest.raises(ValueError):
        BarExecutionModel(slip_types=["limit"])


def test_auction_bps_adds_an_adverse_term_to_auctions_only():
    b = bar(1000, 1100, 900, 1000, v=1000)
    inst = Instrument("A", tick_size=D("0.01"))
    model = BarExecutionModel(auction_bps=D(20))
    for side, want in ((Side.BUY, D("1002")), (Side.SELL, D("998"))):
        assert (
            model.execute(Order(1, "A", side, D(1), OrderType.AT_OPEN), D(1), b, inst).price == want
        )
        assert (
            model.execute(Order(2, "A", side, D(1), OrderType.AT_CLOSE), D(1), b, inst).price
            == want
        )
        assert model.execute(Order(3, "A", side, D(1), OrderType.MARKET), D(1), b, inst).price == D(
            1000
        )
    # still clamped to the bar
    narrow = bar(1000, 1000, 1000, 1000)
    assert model.execute(
        Order(4, "A", Side.BUY, D(1), OrderType.AT_OPEN), D(1), narrow, inst
    ).price == D(1000)


# -- validation and config ------------------------------------------------------------


def test_touchfill_validation_and_build_fill():
    for bad in (
        {"policy": "x"},
        {"p": 1.5},
        {"through_ticks": 0},
        {"perc": D(0)},
        {"queue_ratio": D(-1)},
    ):
        with pytest.raises(ValueError):
            TouchFill(**bad)
    fill = build_fill(
        {"policy": "queue", "queue_ratio": "0.5", "perc": "0.8", "profile": {"shape": "path"}}
    )
    assert fill.policy == "queue" and fill.queue_ratio == D("0.5") and fill.profile.shape == "path"
    assert build_fill({}).policy == "touch"
    with pytest.raises(ValueError, match="unknown keys"):
        build_fill({"polcy": "touch"})
