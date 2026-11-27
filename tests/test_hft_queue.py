"""Queue-position models: formulas, boundary identities, Monte-Carlo oracle, fill rules."""

from __future__ import annotations

import math
import random
from decimal import Decimal

import pytest

from vietquant.hft import (
    ConstantLatency,
    FrontQueue,
    HftAsset,
    HftBacktest,
    Order,
    ProbQueue,
    RiskAverseQueue,
    StrictCrossQueue,
    depth_event,
    trade_event,
)
from vietquant.hft.queue import make_queue, power, power2, power3, prob_function

ASSET = HftAsset(tick_size=Decimal(1))


def _order(front: float, cum_trade: float = 0.0) -> Order:
    o = Order(1, 1, 100, 1)
    o.front, o.cum_trade = front, cum_trade
    return o


# ---- closed forms -----------------------------------------------------------------------


@pytest.mark.parametrize("f,b", [(1.0, 1.0), (3.0, 7.0), (10.0, 2.0), (0.5, 4.0)])
def test_probability_functions_match_closed_forms(f: float, b: float) -> None:
    n = 3.0
    assert power(n)(f, b) == pytest.approx(b**n / (b**n + f**n))
    assert power2(n)(f, b) == pytest.approx(b**n / (b + f) ** n)
    assert power3(n)(f, b) == pytest.approx(1 - (f / (f + b)) ** n)
    assert prob_function("log")(f, b) == pytest.approx(
        math.log(1 + b) / (math.log(1 + b) + math.log(1 + f))
    )
    assert prob_function("log2")(f, b) == pytest.approx(math.log(1 + b) / math.log(1 + b + f))
    # Power(1) is the uniform-cancellation model b / (b + f)
    assert power(1.0)(f, b) == pytest.approx(b / (b + f))


@pytest.mark.parametrize(
    "fn", [power(2), power2(2), power3(2), prob_function("log"), prob_function("log2")]
)
def test_probability_boundaries(fn) -> None:
    assert fn(0.0, 5.0) == 1.0  # head of the queue: every decrease is behind us
    assert math.isnan(fn(0.0, 0.0))  # 0/0 as in IEEE arithmetic; the update absorbs it
    assert fn(5.0, 0.0) == 0.0  # tail: every decrease is in front
    assert 0.0 < fn(3.0, 4.0) < 1.0


def test_prob_function_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        prob_function("nope")
    with pytest.raises(ValueError):
        prob_function("power", 0)
    with pytest.raises(ValueError):
        make_queue("nope")
    with pytest.raises(ValueError):
        make_queue({"model": "prob", "fn": "power", "bogus": 1})


# ---- ProbQueue update identities ----------------------------------------------------------


def test_prob_depth_update_identities() -> None:
    q = ProbQueue.power(1.0)
    # head of queue: decreases are all behind -> front unchanged
    o = _order(0.0)
    q.on_depth(o, 10, 6)
    assert o.front == 0.0
    # tail of queue (back = 0): the whole decrease is in front
    o = _order(10.0)
    q.on_depth(o, 10, 6)
    assert o.front == 6.0  # 10 - 4, also clamped by new qty 6
    # Power(1): front - chg * front / (front + back), hand value
    o = _order(6.0)
    q.on_depth(o, 10, 5)  # back = 4, chg = 5, p = 0.4
    assert o.front == pytest.approx(6.0 - 5 * 6.0 / 10.0)
    # a net add only clamps
    o = _order(6.0)
    q.on_depth(o, 10, 12)
    assert o.front == 6.0
    o = _order(6.0)
    q.on_depth(o, 10, 4)  # chg = 6 -> clamped to new qty 4 after estimate
    assert o.front <= 4.0


def test_prob_trade_driven_decrease_is_not_double_counted() -> None:
    q = ProbQueue.power(1.0)
    o = _order(8.0)
    q.on_trade(o, 3)  # front 5, cum_trade 3
    q.on_depth(o, 12, 9)  # level fell by 3, fully explained by the trade
    assert o.front == 5.0
    assert o.cum_trade == 0.0


def test_prob_spill_to_front_when_decrease_exceeds_back() -> None:
    q = ProbQueue(lambda f, b: 1.0)  # p = 1: all decrease assumed behind us
    o = _order(5.0)
    q.on_depth(o, 8, 0)  # back = 3, chg = 8; min(3 - 8, 0) = -5 spills to the front
    assert o.front == 0.0 or o.front == -0.0


def _mc_front_after_removal(
    front: int, back: int, chg: int, seed: int, trials: int
) -> tuple[float, float]:
    """Independent oracle: ``front + back`` unit orders, ours in position ``front``; ``chg`` units
    chosen uniformly at random disappear.  Returns mean/stderr of units removed ahead of us."""
    rng = random.Random(seed)
    total = front + back
    counts = []
    for _ in range(trials):
        removed = rng.sample(range(total), chg)  # unit i < front is ahead of us
        counts.append(sum(1 for i in removed if i < front))
    mean = sum(counts) / trials
    var = sum((c - mean) ** 2 for c in counts) / (trials - 1)
    return mean, math.sqrt(var / trials)


@pytest.mark.parametrize("front,back,chg", [(6, 4, 5), (2, 18, 7), (15, 5, 9)])
def test_power1_matches_monte_carlo_of_uniform_cancellations(
    front: int, back: int, chg: int
) -> None:
    mean_ahead, stderr = _mc_front_after_removal(front, back, chg, seed=11, trials=20_000)
    q = ProbQueue.power(1.0)
    o = _order(float(front))
    q.on_depth(o, front + back, front + back - chg)
    model_removed_ahead = front - o.front
    assert abs(model_removed_ahead - mean_ahead) < 4 * stderr + 1e-9


def test_fill_probability_after_cancel_burst_matches_monte_carlo() -> None:
    """After a cancel burst a trade of size t fills us iff fewer than t units remain ahead; the
    model's front is the MC mean, so it fills exactly when the MC probability is far above 1/2."""
    front, back, chg = 8, 12, 10
    rng = random.Random(5)
    total = front + back

    def mc_fill_prob(t: int) -> float:
        hits = 0
        for _ in range(20_000):
            removed = rng.sample(range(total), chg)
            ahead = front - sum(1 for i in removed if i < front)
            hits += ahead < t
        return hits / 20_000

    q = ProbQueue.power(1.0)
    for t, expect_fill in ((9, True), (1, False)):
        o = _order(float(front))
        q.on_depth(o, total, total - chg)
        q.on_trade(o, t)
        model_filled = q.filled_lots(o) > 0
        prob = mc_fill_prob(t)
        assert model_filled is expect_fill
        assert (prob > 0.9) if expect_fill else (prob < 0.1)


# ---- engine-level fill rules ----------------------------------------------------------------


def _bt(tape, queue, latency=None, **kw):
    return HftBacktest(tape, ASSET, queue=queue, latency=latency or ConstantLatency(0, 0), **kw)


def _book(ts: int = 0):
    return [
        depth_event(ts, ts, 1, 100, 10),
        depth_event(ts, ts, -1, 102, 10),
    ]


def _run_to_end(bt: HftBacktest, step: int = 1_000) -> None:
    while bt.elapse(step):
        pass


def test_risk_averse_never_fills_on_depth_decrease() -> None:
    tape = _book() + [
        depth_event(10, 10, 1, 100, 6),
        depth_event(20, 20, 1, 100, 2),
        depth_event(30, 30, 1, 100, 0),  # level fully removed by cancels: still no fill
        depth_event(40, 40, 1, 100, 5),
    ]
    bt = _bt(tape, RiskAverseQueue())
    bt.elapse(1)
    bt.submit_buy_ticks(1, 100, 1)
    _run_to_end(bt)
    assert bt.fills == []
    assert bt.orders[1].status.name == "NEW"


def test_risk_averse_fills_when_trades_deplete_the_queue() -> None:
    tape = _book() + [
        depth_event(10, 10, 1, 100, 6),  # clamp: queue ahead = 6
        trade_event(20, 20, -1, 100, 5),  # 1 left ahead
        trade_event(30, 30, -1, 100, 1),  # exactly exhausted -> front 0 -> not yet
        trade_event(40, 40, -1, 100, 1),  # one more lot trades -> ours
    ]
    bt = _bt(tape, RiskAverseQueue())
    bt.elapse(1)
    bt.submit_buy_ticks(1, 100, 1)
    _run_to_end(bt)
    assert [(f.exch_ts, f.price, f.qty, f.maker) for f in bt.fills] == [(40, 100, 1, True)]


def test_trade_through_fills_regardless_of_queue() -> None:
    tape = _book() + [trade_event(10, 10, -1, 99, 1)]  # a seller hit 99 < our bid 100
    for queue in (RiskAverseQueue(), ProbQueue.power(2), FrontQueue()):
        bt = _bt(tape, queue)
        bt.elapse(1)
        bt.submit_buy_ticks(1, 100, 1)
        _run_to_end(bt)
        assert len(bt.fills) == 1 and bt.fills[0].price == 100
    # a trade *at* the price with a large queue ahead does not
    bt = _bt(_book() + [trade_event(10, 10, -1, 100, 1)], RiskAverseQueue())
    bt.elapse(1)
    bt.submit_buy_ticks(1, 100, 1)
    _run_to_end(bt)
    assert bt.fills == []


def test_strict_cross_queue_ignores_trades_at_the_price() -> None:
    tape = _book() + [trade_event(10, 10, -1, 100, 500), trade_event(20, 20, -1, 99, 1)]
    bt = _bt(tape, StrictCrossQueue())
    bt.elapse(1)
    bt.submit_buy_ticks(1, 100, 1)
    _run_to_end(bt)
    assert [f.exch_ts for f in bt.fills] == [20]


def test_front_queue_fills_on_first_trade_at_price() -> None:
    bt = _bt(_book() + [trade_event(10, 10, -1, 100, 1)], FrontQueue())
    bt.elapse(1)
    bt.submit_buy_ticks(1, 100, 1)
    _run_to_end(bt)
    assert len(bt.fills) == 1


def test_queue_ordering_on_one_tape_front_prob_risk_averse() -> None:
    """Optimism order: Front fills first, Prob later, RiskAverse last."""
    tape = _book() + [
        depth_event(10, 10, 1, 100, 6),  # 4 cancelled
        trade_event(20, 20, -1, 100, 2),
        depth_event(21, 21, 1, 100, 4),
        depth_event(30, 30, 1, 100, 2),  # 2 more cancelled
        trade_event(40, 40, -1, 100, 2),
        depth_event(41, 41, 1, 100, 0),
        trade_event(50, 50, -1, 100, 3),
    ]
    times = {}
    for name, queue in (
        ("front", FrontQueue()),
        ("prob", ProbQueue.power(1.0)),
        ("risk", RiskAverseQueue()),
    ):
        bt = _bt(tape, queue)
        bt.elapse(1)
        bt.submit_buy_ticks(1, 100, 1)
        _run_to_end(bt)
        times[name] = bt.fills[0].exch_ts if bt.fills else math.inf
    assert times["front"] <= times["prob"] <= times["risk"]
    assert times["front"] < times["risk"]


def test_queue_initialised_from_exchange_book_at_arrival() -> None:
    """Entry latency matters: the order joins behind what the exchange shows when it arrives."""
    tape = _book() + [
        depth_event(50, 150, 1, 100, 3),  # exchange sees 3 at t=50, strategy only at 150
    ]
    bt = _bt(tape, RiskAverseQueue(), latency=ConstantLatency(60, 0))
    bt.elapse(10)  # local now = 10; local level still 10
    assert bt.depth.bid_qty_at_tick(100) == 10
    order = bt.submit_buy_ticks(1, 100, 1)
    bt.elapse(100)
    assert bt.x_orders[1].front0 == 3.0
    assert order.status.name == "NEW"
    assert bt.depth.bid_qty_at_tick(100) == 10  # local feed (stamped 150) has not arrived yet
    bt.elapse(50)
    assert bt.depth.bid_qty_at_tick(100) == 3
