"""Accelerated strict-crossing fills vs the event engine, and the vectorised sweep."""

from __future__ import annotations

import random
from decimal import Decimal

import pytest

pytest.importorskip("numpy")

from vietquant.hft import ConstantLatency, HftAsset, HftBacktest, StrictCrossQueue
from vietquant.hft.accel import NO_ASK_FILL, NO_BID_FILL, precompute_fills, sweep_market_maker
from vietquant.hft.data import synthetic_events

ASSET = HftAsset(tick_size=Decimal(1))


def _bruteforce_thresholds(tape, start, interval, lat):
    """Independent re-derivation: replay the exchange book event by event with plain dicts."""
    bids: dict[int, int] = {}
    asks: dict[int, int] = {}
    hist = []  # (ts, kind, best_bid, best_ask, trade side, px)
    for e in sorted(tape, key=lambda e: e.exch_ts):
        if e.kind == 4:
            hist.append((e.exch_ts, "t", None, None, e.side, e.price))
            continue
        book = bids if e.side > 0 else asks
        if e.qty:
            book[e.price] = e.qty
        else:
            book.pop(e.price, None)
        # keep the feed uncrossed like Depth does
        if e.qty and e.side > 0:
            for p in [p for p in asks if p <= e.price]:
                del asks[p]
        if e.qty and e.side < 0:
            for p in [p for p in bids if p >= e.price]:
                del bids[p]
        hist.append(
            (e.exch_ts, "d", max(bids) if bids else None, min(asks) if asks else None, 0, 0)
        )
    out = []
    n = (hist[-1][0] - start) // interval + 1
    for i in range(n):
        lo = start + i * interval + lat
        hi = lo + interval
        ba = bb = None
        for ts, k, b, a, s, p in hist:  # noqa: B007
            if ts <= lo and k == "d":
                ba, bb = a, b
        asks_seen = [ba] if ba is not None else []
        bids_seen = [bb] if bb is not None else []
        sell_low, buy_high = [], []
        for ts, k, b, a, s, p in hist:
            if lo < ts <= hi:
                if k == "t":
                    (buy_high if s > 0 else sell_low).append(p)
                else:
                    if a is not None:
                        asks_seen.append(a)
                    if b is not None:
                        bids_seen.append(b)
        cand_bid = asks_seen + [p + 1 for p in sell_low]
        cand_ask = bids_seen + [p - 1 for p in buy_high]
        out.append(
            (min(cand_bid) if cand_bid else NO_BID_FILL, max(cand_ask) if cand_ask else NO_ASK_FILL)
        )
    return out


def _random_tape(seed: int, n: int = 400):
    rng = random.Random(seed)
    tape = []
    from vietquant.hft import depth_event, trade_event

    tape += [depth_event(0, 0, 1, 99, 5), depth_event(0, 0, -1, 101, 5)]
    t = 0
    for _ in range(n):
        t += rng.randint(5, 40)
        r = rng.random()
        if r < 0.5:
            side = rng.choice((1, -1))
            px = rng.randint(96, 99) if side > 0 else rng.randint(101, 104)
            tape.append(depth_event(t, t, side, px, rng.choice((0, 3, 7))))
        else:
            side = rng.choice((1, -1))
            tape.append(trade_event(t, t, side, rng.randint(97, 103), 2))
    return tape


@pytest.mark.parametrize("seed", range(5))
def test_precompute_matches_bruteforce(seed: int) -> None:
    tape = _random_tape(seed)
    for lat in (0, 7):
        grid = precompute_fills(tape, ASSET, interval_ns=100, entry_latency_ns=lat)
        expected = _bruteforce_thresholds(tape, int(grid.ts[0]), 100, lat)
        got = list(zip(grid.bid_fill.tolist(), grid.ask_fill.tolist(), strict=True))
        assert got == expected[: len(got)]


@pytest.mark.parametrize("seed", range(3))
def test_precomputed_rule_equals_event_engine_with_infinite_queue(seed: int) -> None:
    tape = _random_tape(seed + 20)
    interval, lat = 100, 6
    grid = precompute_fills(tape, ASSET, interval_ns=interval, entry_latency_ns=lat)
    rng = random.Random(seed)
    checked = filled = 0
    for i in range(0, len(grid.ts) - 1, 3):
        start = int(grid.ts[i])
        bid_px = 95 + rng.randint(0, 5)
        # quote at window start (local ``start``), cancel at ``start + interval``
        bt = HftBacktest(tape, ASSET, queue=StrictCrossQueue(), latency=ConstantLatency(lat, 0))
        bt.elapse(start - bt.now)
        bt.submit_buy_ticks(1, bid_px, 1)
        bt.elapse(interval)
        try:
            bt.cancel(1)
        except ValueError:  # already filled and known to the strategy
            pass
        while bt.elapse(10_000):
            pass
        engine_filled = bool(bt.fills)
        # the engine rests the order when it is not marketable; the threshold rule also counts the
        # exchange ask at arrival, so both agree on fill / no fill
        assert engine_filled == (bid_px >= int(grid.bid_fill[i])), (seed, i, bid_px)
        checked += 1
        filled += engine_filled
    assert checked > 5 and 0 < filled < checked


def test_sweep_matches_scalar_reference() -> None:
    asset, tape = synthetic_events(seed=2, duration_s=30, params=None)
    grid = precompute_fills(tape, asset, interval_ns=1_000_000_000)
    hs = [0, 1, 2, 4]
    res = sweep_market_maker(grid, hs, qty_lots=1, max_position=3)
    for j, h in enumerate(hs):
        pos = cash = n = 0
        for i in range(len(grid.ts)):
            b0, a0 = int(grid.bid0[i]), int(grid.ask0[i])
            if b0 <= 0 or a0 >= 1 << 62:
                continue
            p0 = pos  # both sides are decided against the position at window start
            if p0 + 1 <= 3 and b0 - h >= grid.bid_fill[i]:
                pos += 1
                cash -= b0 - h
                n += 1
            if p0 - 1 >= -3 and a0 + h <= grid.ask_fill[i]:
                pos -= 1
                cash += a0 + h
                n += 1
        assert (int(res.final_position[j]), int(res.fills[j])) == (pos, n)
    assert res.fills[0] >= res.fills[-1]  # wider quotes fill less often


def test_accel_rejects_l3_data() -> None:
    from vietquant.hft import Event
    from vietquant.hft import events as ev

    with pytest.raises(ValueError, match="L2"):
        precompute_fills(
            [Event(ev.ADD, 1, 1, 1, 10, 1, 1), Event(ev.DEPTH, 2, 2, 1, 10, 1)],
            ASSET,
            interval_ns=10,
        )
