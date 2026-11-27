"""Market-by-order FIFO queue: zero-latency equivalence with market.book.OrderBook."""

from __future__ import annotations

from decimal import Decimal

from vietquant.core.domain import Instrument
from vietquant.hft import ConstantLatency, HftAsset, HftBacktest, L3FifoQueue
from vietquant.hft import events as ev
from vietquant.hft.data import l3_events_from_ops, synthetic_l3_ops
from vietquant.market.book import OrderBook

ASSET = HftAsset(tick_size=Decimal(1))
MINE = 10**6
SENTINEL = 5 * 10**5
STEP = 1_000_000
START = 1_000_000_000


def _oracle_first_fill(ops, k: int, side: int, price: int) -> int | None:
    """Independent oracle: put our order into a real price-time book after ``k`` ops, followed by a
    large sentinel order behind it, and report the index of the first op that executes us."""
    book = OrderBook(Instrument("T", tick_size=Decimal(1), lot_size=Decimal(1)))
    seq = list(ops[:k]) + [("limit", SENTINEL, side, price, 1000)] + list(ops[k:])
    for i, (op, oid, s, p, lots) in enumerate(seq):
        if i == k:
            book.submit_ticks(MINE, side > 0, price, 1)
        if op == "cancel":
            book.cancel_ticks(oid)
            continue
        out = book.submit_ticks(oid, s > 0, None if op == "market" else p, lots)
        if any(f.maker_id == MINE for f in out.fills):
            return i
    return None


def _engine_first_fill(ops, k: int, side: int, price: int) -> int | None:
    seq = list(ops[:k]) + [("limit", SENTINEL, side, price, 1000)] + list(ops[k:])
    tape = l3_events_from_ops(seq, ASSET, step_ns=STEP, start_ns=START)
    bt = HftBacktest(tape, ASSET, queue=L3FifoQueue(), latency=ConstantLatency(0, 0))
    # op index k happens at START + (k + 1) * STEP; submit just before it
    bt.elapse(START + k * STEP + STEP // 2 - bt.now)
    bt.submit_buy_ticks(1, price, 1) if side > 0 else bt.submit_sell_ticks(1, price, 1)
    while bt.elapse(STEP):
        pass
    if not bt.fills:
        return None
    return (bt.fills[0].exch_ts - START) // STEP - 1


def test_zero_latency_l3_fifo_matches_order_book_matching() -> None:
    fills = 0
    cases = 0
    for seed in range(30):
        ops = synthetic_l3_ops(seed, 260, spread_levels=3, max_qty=5)
        for k, side, price in ((20, 1, 998), (60, -1, 1002), (100, 1, 999), (140, -1, 1001)):
            expected = _oracle_first_fill(ops, k, side, price)
            got = _engine_first_fill(ops, k, side, price)
            # the sentinel op is inserted at index k, so later op indices shift by one
            assert (None if got is None else got) == (None if expected is None else expected), (
                seed,
                k,
            )
            cases += 1
            fills += expected is not None
    assert cases == 120 and fills >= 25  # the comparison exercised real fills


def _tape(*rows):
    return [ev.Event(*r) for r in rows]


def test_l3_fifo_scripted_semantics() -> None:
    A, C = ev.ADD, ev.CANCEL
    tape = _tape(
        (A, 10, 10, 1, 100, 3, 1),  # feed order 1, 3 lots
        (A, 11, 11, 1, 100, 2, 2),  # feed order 2
        (A, 12, 12, -1, 105, 5, 9),
        # (we join behind 1 and 2 at t=20)
        (A, 30, 30, 1, 100, 4, 3),  # feed order 3 joins behind us
        (C, 40, 40, 1, 0, 0, 1),  # order 1 cancelled: we are still behind order 2
        (ev.FILL, 50, 50, 1, 100, 1, 2),  # order 2 partly filled: we are behind it, not hit
        (ev.FILL, 60, 60, 1, 100, 1, 2),  # order 2 done
        (ev.FILL, 70, 70, 1, 100, 1, 3),  # order 3 is behind us: executes -> we are filled
    )
    bt = HftBacktest(tape, ASSET, queue=L3FifoQueue(), latency=ConstantLatency(0, 0))
    bt.elapse(20 - bt.now)
    bt.submit_buy_ticks(7, 100, 2)
    bt.elapse(40)  # t = 60: still resting
    assert bt.fills == []
    assert bt.x_orders[7].front0 == 5.0
    while bt.elapse(100):
        pass
    assert [(f.exch_ts, f.price, f.qty, f.maker) for f in bt.fills] == [(70, 100, 2, True)]


def _modify_case(new_qty: int) -> int:
    A, MOD, F = ev.ADD, ev.MODIFY, ev.FILL
    tape = _tape(
        (A, 10, 10, 1, 100, 3, 1),
        (A, 12, 12, -1, 105, 5, 9),
        # we join at t=20 behind order 1
        (MOD, 30, 30, 1, 100, new_qty, 1),
        (F, 40, 40, 1, 100, 1, 1),
    )
    bt = HftBacktest(tape, ASSET, queue=L3FifoQueue(), latency=ConstantLatency(0, 0))
    bt.elapse(20 - bt.now)
    bt.submit_buy_ticks(7, 100, 1)
    while bt.elapse(100):
        pass
    return len(bt.fills)


def test_l3_modify_down_keeps_priority_modify_up_sends_to_back() -> None:
    assert _modify_case(2) == 0  # smaller: still ahead of us, its fill does not reach us
    assert _modify_case(5) == 1  # larger: re-queued behind us, its fill executes us first
