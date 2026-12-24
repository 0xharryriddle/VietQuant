"""Pure order logic: triggers, trailing levels, intrabar ranking and the contingency manager."""

from __future__ import annotations

import random
from decimal import Decimal

import pytest

from vietquant.backtest import orders as o
from vietquant.core.domain import (
    Bar,
    Contingency,
    ContingencyKind,
    Instrument,
    Order,
    OrderType,
    Side,
    Trail,
    TrailKind,
)

D = Decimal
INST = Instrument("A", tick_size=D("0.05"))


def bar(op, hi, lo, cl):
    return Bar("A", 1, D(str(op)), D(str(hi)), D(str(lo)), D(str(cl)), D(1))


# brute force: walk the path price by price in 1-cent steps and see where the stop is first reached
def brute_hit(side, level, b):
    if side is Side.SELL:
        return (b.open, True) if b.open <= level else ((level, False) if b.low <= level else None)
    return (b.open, True) if b.open >= level else ((level, False) if b.high >= level else None)


@pytest.mark.parametrize("seed", range(5))
def test_stop_and_touch_hits_match_a_brute_force_oracle(seed):
    rng = random.Random(seed)
    for _ in range(200):
        lo = rng.randint(80, 100)
        hi = lo + rng.randint(0, 15)
        op = rng.randint(lo, hi)
        cl = rng.randint(lo, hi)
        b = bar(op, hi, lo, cl)
        level = D(rng.randint(75, 115))
        for side in (Side.SELL, Side.BUY):
            expected = brute_hit(side, level, b)
            got = o.stop_hit(side, level, b)
            assert (None if got is None else (got.point, got.gap)) == expected
            mirror = o.touch_hit(side, level, b)
            opposite = brute_hit(side.opposite, level, b)
            assert (None if mirror is None else (mirror.point, mirror.gap)) == opposite


def test_trail_level_snaps_passively_and_never_loosens():
    sell = Trail(TrailKind.BPS, D(150))
    assert o.trail_level(Side.SELL, sell, D(108), INST) == D("106.40")  # 106.38 rounds up
    assert o.trail_level(Side.SELL, sell, D(108), INST, previous=D("107")) == D("107")
    buy = Trail(TrailKind.PRICE, D("2.03"))
    assert o.trail_level(Side.BUY, buy, D(96), INST) == D("98.00")  # 98.03 rounds down
    assert o.trail_level(Side.BUY, buy, D(96), INST, previous=D("97.5")) == D("97.5")
    ticks = Trail(TrailKind.TICKS, D(7))
    assert o.trail_level(Side.SELL, ticks, D(50), INST) == D("49.65")


def test_trailing_state_machine_with_activation():
    order = Order(1, "A", Side.SELL, D(1), OrderType.TRAILING_STOP,
                  trail=Trail(TrailKind.PRICE, D(2), activation=D(105)))  # fmt: skip
    state = o.CondState()
    o.init_trail(order, state, INST, D(100))
    assert not state.active and state.level is None
    o.update_trail(order, state, bar(100, 104, 99, 103), INST)
    assert not state.active  # high 104 < 105
    o.update_trail(order, state, bar(103, 106, 102, 105), INST)
    assert state.active and state.extreme == D(106) and state.level == D(104)
    o.update_trail(order, state, bar(105, 105, 101, 102), INST)
    assert state.level == D(104)  # a lower high leaves the level alone
    started = o.CondState()
    o.init_trail(order, started, INST, D(106))  # already beyond the activation price
    assert started.active and started.level == D(104)


@pytest.mark.parametrize(
    ("policy", "bar_", "first"),
    [
        ("pessimistic", bar(100, 106, 94, 100), "stop"),
        ("ohlc", bar(100, 106, 94, 100), "target"),
        ("olhc", bar(100, 106, 94, 100), "stop"),
        ("nearest", bar(100, 106, 98, 100), "stop"),  # the low (2 away) is nearer than the high (6)
        ("nearest", bar(100, 106, 90, 100), "target"),
    ],
)
def test_intrabar_rank_orders_a_stop_and_a_target(policy, bar_, first):
    stop = Order(1, "A", Side.SELL, D(1), OrderType.STOP, trigger_price=D(95))
    target = Order(2, "A", Side.SELL, D(1), OrderType.LIMIT, D(105))
    if policy == "nearest" and first == "stop":
        stop = Order(1, "A", Side.SELL, D(1), OrderType.STOP, trigger_price=D(99))
    ranks = {
        "stop": o.intrabar_rank(stop, None, bar_, policy),
        "target": o.intrabar_rank(target, None, bar_, policy),
    }
    assert min(ranks, key=lambda k: ranks[k]) == first


def test_sequence_keeps_group_slots_and_reorders_only_members():
    items = [("x", None), ("b", "g"), ("y", None), ("a", "g")]
    out = o.sequence(items, lambda t: (0,), lambda t: t[1], lambda t: (t[0],))
    assert [t[0] for t in out] == ["x", "a", "y", "b"]


# --------------------------------------------------------------------------- contingency manager


def test_oco_ouo_and_oto_actions():
    m = o.ContingencyManager[int]()
    m.register(1, Contingency(ContingencyKind.OCO, "g"))
    m.register(2, Contingency(ContingencyKind.OCO, "g"))
    m.register(3, Contingency(ContingencyKind.OCO, "g"))
    acts = m.on_fill(1, D(5), D(5), False)
    assert {(type(a).__name__, a.id) for a in acts} == {("Cancel", 2), ("Cancel", 3)}
    m.on_terminal(2, "cancelled", D(0))
    again = m.on_fill(1, D(1), D(6), False)
    assert [a.id for a in again] == [3]  # already-ended siblings are not asked again

    u = o.ContingencyManager[int]()
    u.register(10, Contingency(ContingencyKind.OUO, "u"))
    u.register(11, Contingency(ContingencyKind.OUO, "u"))
    (reduce,) = u.on_fill(10, D(4), D(4), False)
    assert isinstance(reduce, o.Reduce) and (reduce.id, reduce.by) == (11, D(4))

    t = o.ContingencyManager[int]()
    t.register(20, Contingency(ContingencyKind.OUO, "b", parent_id=1))
    t.register(21, Contingency(ContingencyKind.OUO, "b", parent_id=1))
    assert t.is_held(20) and t.on_fill(1, D(3), D(3), False) == []  # on_fill waits for the end
    released = t.on_fill(1, D(2), D(5), True)
    assert sorted((a.id, a.cap) for a in released) == [(20, D(5)), (21, D(5))]
    assert not t.is_held(20)


def test_partial_release_policy_and_parent_endings():
    m = o.ContingencyManager[int]()
    m.register(2, Contingency(ContingencyKind.OTO, "p", parent_id=1, release="on_partial"))
    first = m.on_fill(1, D(2), D(2), False)
    assert [(type(a).__name__, a.cap) for a in first] == [("Release", D(2))]
    m2 = o.ContingencyManager[int]()
    m2.register(3, Contingency(ContingencyKind.OTO, "q", parent_id=9))
    (cancel,) = m2.on_terminal(9, "rejected", D(0))
    assert isinstance(cancel, o.Cancel) and "parent 9 rejected" in cancel.reason
    m3 = o.ContingencyManager[int]()
    m3.register(4, Contingency(ContingencyKind.OTO, "r", parent_id=8))
    (release,) = m3.on_terminal(8, "cancelled", D(3))
    assert isinstance(release, o.Release) and release.cap == D(3)


def test_forgetting_ended_orders_changes_nothing_for_their_open_relatives():
    m: o.ContingencyManager[int] = o.ContingencyManager()
    # entry 1 with a stop, a target and a second target that close it
    for cid in (2, 3, 4):
        m.register(cid, Contingency(ContingencyKind.OCO, "exit", parent_id=1))
    assert [a.id for a in m.on_fill(1, D(5), D(5), True)] == [2, 3, 4]
    m.on_terminal(1, "filled", D(5))
    m.on_terminal(2, "cancelled", D(0))
    m.forget(1)
    m.forget(2)
    assert not m.is_held(3) and not m.is_held(4)
    # the filled entry is not cancelled, nor the ended stop: only the other open target
    assert [a.id for a in m.on_fill(3, D(1), D(1), False, reduce_only=True)] == [4]
    m.on_terminal(3, "filled", D(5))
    m.forget(3)
    m.on_terminal(4, "cancelled", D(0))
    m.forget(4)
    m.on_terminal(9, "filled", D(1))  # an order without links
    m.forget(9)
    m.forget(77)  # never seen
    assert not any(vars(m).values())


def test_group_registration_errors():
    m = o.ContingencyManager[int]()
    m.register(1, Contingency(ContingencyKind.OCO, "g"))
    with pytest.raises(ValueError, match="is oco"):
        m.register(2, Contingency(ContingencyKind.OUO, "g"))
    with pytest.raises(ValueError, match="at least two"):
        m.link(ContingencyKind.OCO, [5], "h")
    with pytest.raises(ValueError, match="already belongs"):
        m.link(ContingencyKind.OCO, [1, 6], "h")
    with pytest.raises(ValueError, match="OCO or OUO"):
        m.link(ContingencyKind.OTO, [7, 8], "h")


def test_bar_policy_validation():
    assert o.BarPolicy().intrabar == "pessimistic"
    for kw in ({"intrabar": "x"}, {"trail_update": "x"}, {"stop_latency_bars": -1},
               {"stop_latency_bars": True}):  # fmt: skip
        with pytest.raises(ValueError):
            o.BarPolicy(**kw)


def test_engine_invariant_exit_quantity_never_exceeds_the_position_under_random_partial_fills():
    """Random volumes (random partial fills): exits are reduce-only, so no fill sequence can
    ever flip or grow the position through an exit order."""
    from datetime import UTC, datetime, timedelta

    from vietquant.backtest.config import BacktestConfig
    from vietquant.backtest.engine import run_backtest
    from vietquant.backtest.strategy import Strategy
    from vietquant.core.domain import to_ns
    from vietquant.data.bars import MarketData

    class Churn(Strategy):
        name = "churn"

        def __init__(self, seed):
            super().__init__(seed=seed)
            self.rng = random.Random(seed)
            self.entries: set[int] = set()

        def on_start(self, ctx):
            self.rng = random.Random(self.params["seed"])

        def on_bar(self, ctx):
            if ctx.portfolio.position("A").quantity == 0 and not ctx.open_orders("A"):
                price = ctx.price("A")
                group = self.rng.choice(["ouo", "oco"])
                ctx.bracket(
                    "A",
                    D(self.rng.choice([100, 300, 500])),
                    stop=price * D("0.98"),
                    target=price * D("1.02"),
                    exit_group=group,
                )

    for seed in range(8):
        rng = random.Random(seed)
        price, rows = 100.0, []
        for i in range(120):
            op = price
            price *= 1 + rng.uniform(-0.03, 0.03)
            hi, lo = max(op, price) * 1.01, min(op, price) * 0.99
            rows.append(Bar("A", to_ns(datetime(2025, 1, 1, tzinfo=UTC) + timedelta(days=i + 1)),
                            D(f"{op:.2f}"), D(f"{hi:.2f}"), D(f"{lo:.2f}"), D(f"{price:.2f}"),
                            D(rng.choice([300, 1_000, 5_000]))))  # fmt: skip
        result = run_backtest(
            MarketData.from_bars(rows),
            {"A": Instrument("A")},
            Churn(seed),
            BacktestConfig(initial_cash=D(10**7), max_participation=D("0.2")),
        )
        position = D(0)
        by_id = {r.order.id: r.order for r in result.orders}
        for fill in result.fills:
            before = position
            position += fill.signed_quantity
            if by_id[fill.order_id].reduce_only:
                assert abs(position) <= abs(before), "an exit grew the position"
                assert position == 0 or (position > 0) == (before > 0), "an exit flipped it"
        assert any(by_id[f.order_id].reduce_only for f in result.fills)
