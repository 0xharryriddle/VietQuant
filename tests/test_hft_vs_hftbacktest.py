"""Cross-check against the real hftbacktest (skipped when it is not installed).

Run with ``uv run --no-sync --with hftbacktest pytest tests/test_hft_vs_hftbacktest.py``.  The same
requoting strategy (one post at the best bid and ask, replaced when the touch moves, position cap)
runs on the same deterministic synthetic L2 tape in ``vietquant.hft`` and in hftbacktest's
``HashMapMarketDepthBacktest``; local positions at every step, every order's final status and
executed size, and the final exchange position and cash must agree.

hftbacktest's ``PartialFillExchange`` raises ``InvalidOrderStatus`` when a fill executes *exactly*
the remaining size (it only removes an order from its book when the fill is strictly larger), so for
that exchange the orders are sent 1e-9 lots smaller there; this changes no decision (executable
sizes are whole lots) and only the cash agrees to 1e-6 relative instead of exactly.  hftbacktest's
strategy-side ``position()`` / ``state_values()`` ignore partial fills, so with multi-lot orders the
position is rebuilt from each order's executed size (``qty - leaves_qty``) and the cash is not
compared.
"""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")
hb = pytest.importorskip("hftbacktest")

from vietquant.hft import (  # noqa: E402
    ConstantLatency,
    HftBacktest,
    ProbQueue,
    RiskAverseQueue,
)
from vietquant.hft import events as ev  # noqa: E402
from vietquant.hft.data import synthetic_events  # noqa: E402
from vietquant.market.flow import FlowParams  # noqa: E402

TICK = 0.01
QUEUES = {
    "risk_averse": (lambda a: a.risk_adverse_queue_model(), RiskAverseQueue),
    "power1": (lambda a: a.power_prob_queue_model(1.0), lambda: ProbQueue.power(1.0)),
    "power2": (lambda a: a.power_prob_queue_model(2.0), lambda: ProbQueue.power(2.0)),
    "power3": (lambda a: a.power_prob_queue_model(3.0), lambda: ProbQueue.power(3.0)),
    "power2_n2": (lambda a: a.power_prob_queue_model2(2.0), lambda: ProbQueue.power2(2.0)),
    "power2_n3": (lambda a: a.power_prob_queue_model2(3.0), lambda: ProbQueue.power2(3.0)),
    "power3_n2": (lambda a: a.power_prob_queue_model3(2.0), lambda: ProbQueue.power3(2.0)),
    "power3_n3": (lambda a: a.power_prob_queue_model3(3.0), lambda: ProbQueue.power3(3.0)),
    "log": (lambda a: a.log_prob_queue_model(), ProbQueue.log),
    "log2": (lambda a: a.log_prob_queue_model2(), ProbQueue.log2),
}


def _to_hbt(tape):
    arr = np.zeros(len(tape), dtype=hb.event_dtype)
    kinds = {ev.DEPTH: hb.DEPTH_EVENT, ev.SNAPSHOT: hb.DEPTH_EVENT, ev.TRADE: hb.TRADE_EVENT}
    for i, e in enumerate(tape):
        flags = hb.BUY_EVENT if e.side > 0 else hb.SELL_EVENT
        arr[i] = (
            kinds[e.kind] | hb.EXCH_EVENT | hb.LOCAL_EVENT | flags,
            e.exch_ts,
            e.local_ts,
            round(e.price * TICK, 2),
            float(e.qty),
            0,
            0,
            0,
        )
    return arr


class _Vq:
    def __init__(self, tape, asset, queue, exchange, latency):
        self.bt = HftBacktest(
            tape, asset, queue=queue(), exchange=exchange, latency=ConstantLatency(*latency)
        )
        self.cancelled: set[int] = set()

    def elapse(self, ns):
        return self.bt.elapse(ns)

    def best(self):
        d = self.bt.depth
        return (d.best_bid_tick, d.best_ask_tick) if d.has_bid and d.has_ask else (None, None)

    def position(self):
        return self.bt.position

    def active(self, oid):
        o = self.bt.orders.get(oid)
        return o is not None and o.status.active and oid not in self.cancelled

    def price(self, oid):
        return self.bt.orders[oid].price

    def cancel(self, oid):
        self.bt.cancel(oid)
        self.cancelled.add(oid)

    def submit(self, side, oid, price, qty):
        (self.bt.submit_buy_ticks if side > 0 else self.bt.submit_sell_ticks)(oid, price, qty)

    def result(self, ids):
        st = self.bt.exchange_state
        rows = {i: (int(self.bt.orders[i].status), self.bt.orders[i].exec_qty) for i in ids}
        return rows, st.position, float(st.balance)


class _Hb:
    def __init__(self, arr, queue, exchange, latency):
        asset = hb.BacktestAsset().data(arr).linear_asset(1.0)
        asset = asset.constant_order_latency(*latency)
        asset = queue(asset)
        asset = (
            asset.partial_fill_exchange()
            if exchange == "partial"
            else asset.no_partial_fill_exchange()
        )
        asset = asset.tick_size(TICK).lot_size(1.0).last_trades_capacity(1000)
        self.h = hb.HashMapMarketDepthBacktest([asset])
        self.cancelled: set[int] = set()
        self.sent: list[tuple[int, int]] = []
        self.shrink = 1e-9 if exchange == "partial" else 0.0  # see the module docstring

    def elapse(self, ns):
        return self.h.elapse(ns) == 0

    def best(self):
        d = self.h.depth(0)
        if d.best_bid_tick > 0 and d.best_ask_tick < 10**9:
            return int(d.best_bid_tick), int(d.best_ask_tick)
        return None, None

    def position(self):
        # hftbacktest's *local* state applies only the last fill of an order (and only once it is
        # FILLED), so partial fills never reach ``position()``.  The strategy-visible position is
        # rebuilt from the executed size of every order, as of the response last received.
        total = 0
        for oid, side in self.sent:
            o = self.h.orders(0).get(oid)
            if o is not None:
                total += side * int(round(o.qty - o.leaves_qty))
        return total

    def active(self, oid):
        o = self.h.orders(0).get(oid)
        return o is not None and o.status in (0, 1, 5) and oid not in self.cancelled

    def price(self, oid):
        return int(self.h.orders(0).get(oid).price_tick)

    def cancel(self, oid):
        self.h.cancel(0, oid, False)
        self.cancelled.add(oid)

    def submit(self, side, oid, price, qty):
        send = self.h.submit_buy_order if side > 0 else self.h.submit_sell_order
        self.sent.append((oid, side))
        send(0, oid, price * TICK, float(qty) - self.shrink, hb.GTC, hb.LIMIT, False)

    def result(self, ids):
        rows = {}
        for i in ids:
            o = self.h.orders(0).get(i)
            rows[i] = (
                (int(o.status), int(round(o.qty - o.leaves_qty))) if o is not None else (None, None)
            )
        return rows, self.position(), float(self.h.state_values(0).balance)


def _strategy(api, steps, step_ns, qty, max_position):
    live: dict[int, int] = {}
    next_id = 1
    trace = []
    for _ in range(steps):
        if not api.elapse(step_ns):
            break
        bid, ask = api.best()
        pos = api.position()
        trace.append(pos)
        if bid is None:
            continue
        for side, price, allowed in (
            (1, bid, pos + qty <= max_position),
            (-1, ask, pos - qty >= -max_position),
        ):
            oid = live.get(side)
            if oid is not None and api.active(oid):
                if api.price(oid) == price and allowed:
                    continue
                if oid not in api.cancelled:
                    api.cancel(oid)
            if not allowed:
                continue
            live[side] = next_id
            api.submit(side, next_id, price, qty)
            next_id += 1
    return trace, next_id - 1


@pytest.fixture(scope="module")
def tapes():
    flow = FlowParams(limit_rate=60.0, market_rate=40.0, cancel_rate=3.0)
    out = {}
    for feed in (0, 500_000):
        asset, tape = synthetic_events(
            seed=3, duration_s=40, params=flow, feed_latency_ns=feed, snapshot_interval_ms=10
        )
        out[feed] = (asset, tape, _to_hbt(tape))
    return out


def _compare(tapes, feed, queue, exchange, latency, qty):
    asset, tape, arr = tapes[feed]
    hq, vq = QUEUES[queue]
    ours = _Vq(tape, asset, vq, exchange, latency)
    theirs = _Hb(arr, hq, exchange, latency)
    trace_a, n_a = _strategy(ours, 300, 100_000_000, qty, 3 * qty)
    trace_b, n_b = _strategy(theirs, 300, 100_000_000, qty, 3 * qty)
    assert trace_a == trace_b, "local position trace differs"
    assert n_a == n_b
    rows_a, pos_a, bal_a = ours.result(range(1, n_a + 1))
    rows_b, pos_b, bal_b = theirs.result(range(1, n_b + 1))
    assert rows_a == rows_b
    assert pos_a == pos_b
    if qty == 1:  # hftbacktest's local cash is only right when each order fills in one piece
        assert bal_a == pytest.approx(bal_b, rel=1e-6, abs=1e-6)
    assert sum(1 for r in rows_a.values() if r[1]) > 5  # the comparison saw real fills
    return rows_a


@pytest.mark.parametrize("queue", sorted(QUEUES))
@pytest.mark.parametrize("exchange", ["no_partial", "partial"])
def test_matches_hftbacktest_one_lot_constant_latency(tapes, queue, exchange) -> None:
    _compare(tapes, 0, queue, exchange, (1_000_000, 1_000_000), 1)


@pytest.mark.parametrize("exchange", ["no_partial", "partial"])
@pytest.mark.parametrize("latency", [(0, 0), (300_000, 2_000_000), (5_000_000, 1_000_000)])
@pytest.mark.parametrize("feed", [0, 500_000])
def test_matches_hftbacktest_across_latencies_and_feed_latency(tapes, exchange, latency, feed):
    _compare(tapes, feed, "power2_n3", exchange, latency, 1)


@pytest.mark.parametrize("queue", ["risk_averse", "power3", "log"])
def test_partial_fill_exchange_matches_with_multi_lot_orders(tapes, queue) -> None:
    rows = _compare(tapes, 0, queue, "partial", (1_000_000, 1_000_000), 3)
    # multi-lot orders produce genuine partial fills (0 < executed < 3)
    assert any(0 < r[1] < 3 for r in rows.values())
