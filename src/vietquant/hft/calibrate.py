"""Calibrate the tick simulator from recorded data: feed latency, order latency, queue model, fees.

Everything here reads a recording (runtime events from the recorder or the lake, or an hft tape)
and returns plain data plus a :class:`CalibratedHft` that builds the settings for
:class:`~vietquant.hft.engine.HftBacktest` (``latency=``, ``queue=``, ``fees=``) or a
``vietquant hft run`` config.

Feed latency
------------
``ts_init - ts_event`` of every market event, per instrument and event kind, with quantiles
(:func:`feed_latency`).  The minimum is reported next to the quantiles.  A negative value is clock
skew between the exchange stamp and the local clock (the local clock runs behind the venue's); it
is counted, flagged in :meth:`CalibratedHft.report` and noted in ``notes``, not hidden.
``HftBacktest`` raises such local stamps to the exchange stamp (lookahead otherwise).

Order latency
-------------
From the ``OrderEvent`` s of a paper/testnet/live recording (:func:`order_latency`): the time from
the ``SUBMITTED`` event (local clock) to the first venue-stamped answer is the *entry* latency, and
that answer's ``ts_init - ts_event`` is the *response* latency (see
:mod:`vietquant.hft.divergence` for the clock convention).  With at least ``min_rows`` answered
orders :func:`fit_latency` returns the empirical, time-varying
:class:`~vietquant.hft.latency.IntpOrderLatency` table; with fewer it returns a constant latency at
the medians; without any order it falls back to the *feed latency as order latency* assumption of
hftbacktest (:class:`~vietquant.hft.latency.FeedLatency`) and says so.

Queue model
-----------
**Which existing model predicts fills best, and with which parameter?**  The engine's fill models
(:mod:`vietquant.hft.queue`) differ in where a resting order stands in the queue and how a level
that shrinks without trades (cancellations) moves it.  Executions are visible in a tape, *where in
the queue a cancellation happened is not*, so the best model cannot be read off depth and trades
alone.  :func:`fit_queue` therefore scores each candidate (front, risk-averse, probabilistic
``power(n)``, ``power2``, ``power3``, ``log``, ``log2``) against an observed outcome:

``mode="l3"``
    The tape carries market-by-order events (add/cancel/fill).  The truth is exact: the engine
    replays the market-by-order tape with the FIFO queue (:class:`~vietquant.hft.queue.L3FifoQueue`)
    and probe orders; the candidates run on the **market-by-price projection** of the same tape
    (depth levels and trades only, what a venue like Hyperliquid or Binance gives) with the same
    probes.  The best model is the one whose fills best match the exact ones.
``mode="fills"``
    A recording of real resting limit orders (:mod:`vietquant.hft.divergence`): the candidates
    replay the same orders and are scored on when the real fills happened.
``mode="bracket"``
    Nothing observed: the tape alone cannot identify the cancellation placement.  The result
    carries the bracket (``front`` is the optimistic and ``risk_averse`` the pessimistic fill
    rate), ``identified=False`` and recommends ``risk_averse``.

**Estimator.**  For every probe order ``i`` (one lot posted at the touch or ``k`` ticks behind at
local time ``t_i``, cancelled after ``H``), with ``T_i`` the time to its first fill (``H`` when it
did not fill), the loss of a candidate ``m`` is

    ``loss(m) = mean_i | min(T_i^m, H) - min(T_i^truth, H) | / H``

(a censored absolute fill-time error in units of the horizon: 0 is a perfect forecast, 1 means every
probe was off by the whole horizon).  The candidate with the smallest loss wins; the ``n`` of the
best ``power`` family is then refined by a short multiplicative line search.  Ties go to the
earlier (simpler) candidate.

Fees
----
:func:`fit_fees` reads the fee and liquidity of every recorded fill, reports effective maker and
taker basis points and the nearest tier of a venue's schedule (:mod:`vietquant.hft.fees`).
"""

from __future__ import annotations

import json
import math
import random
import statistics
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from functools import reduce
from math import gcd
from pathlib import Path
from typing import Any

from vietquant import diagnostics as diag
from vietquant.hft import events as ev
from vietquant.hft.asset import FeeModel, HftAsset
from vietquant.hft.divergence import (
    OrderIntent,
    RealOrder,
    SimRun,
    implied_fee_model,
    orders_from_events,
    replay_intents,
)
from vietquant.hft.engine import HftBacktest
from vietquant.hft.events import Event
from vietquant.hft.fees import FeeSchedule, FeeTier
from vietquant.hft.latency import ConstantLatency, FeedLatency, IntpOrderLatency, LatencyModel
from vietquant.hft.queue import make_queue

D = Decimal
SCHEMA = "vietquant.hft.calibration/1"
_FEED = diag.probe(__name__, "feed_latency")
_ORDER = diag.probe(__name__, "order_latency")
_QUEUE = diag.probe(__name__, "queue_fit")
_FEES = diag.probe(__name__, "fees")
_ALL = diag.probe(__name__, "calibrate")

QUANTILES = (0.5, 0.9, 0.99, 0.999)


# ---- latency statistics ----------------------------------------------------------------------


def quantile(sorted_values: Sequence[float], q: float) -> float:
    """Quantile ``q`` in ``[0, 1]`` of an ascending sample, linear interpolation (R type 7)."""
    if not sorted_values:
        raise ValueError("quantile of an empty sample")
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be in [0, 1]")
    pos = q * (len(sorted_values) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


@dataclass(frozen=True, slots=True)
class LatencyStats:
    """Summary of a latency sample in nanoseconds."""

    n: int
    min: int
    max: int
    mean: float
    std: float
    q50: float
    q90: float
    q99: float
    q999: float
    negative: int = 0  # samples below zero: clock skew

    @classmethod
    def from_samples(cls, samples: Iterable[int]) -> LatencyStats:
        xs = sorted(samples)
        if not xs:
            raise ValueError("no latency samples")
        return cls(
            n=len(xs),
            min=xs[0],
            max=xs[-1],
            mean=statistics.fmean(xs),
            std=statistics.pstdev(xs) if len(xs) > 1 else 0.0,
            q50=quantile(xs, 0.5),
            q90=quantile(xs, 0.9),
            q99=quantile(xs, 0.99),
            q999=quantile(xs, 0.999),
            negative=sum(1 for x in xs if x < 0),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "min_ns": self.min,
            "max_ns": self.max,
            "mean_ns": self.mean,
            "std_ns": self.std,
            "p50_ns": self.q50,
            "p90_ns": self.q90,
            "p99_ns": self.q99,
            "p999_ns": self.q999,
            "negative": self.negative,
        }


def _feed_samples(events: Iterable[Any]) -> dict[str, list[int]]:
    """Latency samples keyed ``"venue:symbol/kind"`` (runtime events) or ``"tape"`` (hft events)."""
    out: dict[str, list[int]] = defaultdict(list)
    for e in events:
        if isinstance(e, Event):
            if e.exch_ts >= 0 and e.local_ts >= 0:
                out["tape"].append(e.local_ts - e.exch_ts)
            continue
        kind = getattr(e, "kind", None)
        if kind in (None, "order", "fill", "log", "position", "account", "timer"):
            continue
        out[f"{getattr(e, 'instrument', '') or '-'}/{kind}"].append(e.ts_init - e.ts_event)
    return out


def feed_latency(events: Iterable[Any]) -> dict[str, LatencyStats]:
    """Feed latency ``ts_init - ts_event`` with quantiles.

    Keys: ``"VENUE:SYMBOL"`` (all kinds of one instrument), ``"VENUE:SYMBOL/kind"`` (one kind),
    ``"VENUE"`` (the whole venue); hft tapes give the single key ``"tape"``.  Order, fill and
    account events are excluded (they are not market-data feed).
    """
    with _FEED:
        samples = _feed_samples(events)
        merged: dict[str, list[int]] = defaultdict(list)
        for key, values in samples.items():
            merged[key] = list(values)
            if key == "tape":
                continue
            inst = key.rsplit("/", 1)[0]
            merged[inst].extend(values)
            venue = inst.split(":", 1)[0]
            if venue != inst:
                merged[venue].extend(values)
        stats = {key: LatencyStats.from_samples(v) for key, v in sorted(merged.items()) if v}
        for key, st in stats.items():
            if "/" not in key:
                diag.gauge(__name__, f"feed_lag_p50_ns[{key}]", st.q50)
        return stats


@dataclass(frozen=True, slots=True)
class OrderLatency:
    """Entry/response/round-trip latency of answered orders, and the rows for the table model."""

    entry: LatencyStats
    response: LatencyStats
    round_trip: LatencyStats
    rows: tuple[tuple[int, int, int], ...]
    venue_clock: bool  # False when ts_event == ts_init everywhere (no venue time in the recording)
    clamped: int = 0  # rows adjusted to satisfy req <= exch <= resp (clock skew)

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry": self.entry.to_dict(),
            "response": self.response.to_dict(),
            "round_trip": self.round_trip.to_dict(),
            "rows": len(self.rows),
            "venue_clock": self.venue_clock,
            "clamped_rows": self.clamped,
        }


def order_latency(source: Iterable[Any] | Sequence[RealOrder]) -> OrderLatency | None:
    """Order latency from runtime events or parsed :class:`RealOrder` s; ``None`` when no order
    was answered (no ``OrderEvent`` after a ``SUBMITTED``)."""
    with _ORDER:
        items = list(source)
        orders = items if items and isinstance(items[0], RealOrder) else orders_from_events(items)
        rows: list[tuple[int, int, int]] = []
        entry: list[int] = []
        resp: list[int] = []
        clamped = 0
        venue_clock = False
        for o in orders:
            if o.answer_exch_ts is None or o.answer_local_ts is None:
                continue
            req, exch, back = o.intent.submit_ts, o.answer_exch_ts, o.answer_local_ts
            entry.append(exch - req)
            resp.append(back - exch)
            venue_clock = venue_clock or exch != back
            fixed_exch = min(max(exch, req), back)
            if fixed_exch != exch or back < req:
                clamped += 1
            rows.append((req, fixed_exch, max(back, fixed_exch)))
        if not rows:
            return None
        rows.sort()
        stats = OrderLatency(
            LatencyStats.from_samples(entry),
            LatencyStats.from_samples(resp),
            LatencyStats.from_samples(b - a for a, _, b in rows),
            tuple(rows),
            venue_clock,
            clamped,
        )
        diag.gauge(__name__, "order_round_trip_p50_ns", stats.round_trip.q50)
        return stats


@dataclass(frozen=True, slots=True)
class LatencyFit:
    """A latency model the engine can run: ``model`` is a ``vietquant hft run`` latency config."""

    model: dict[str, Any]
    source: str
    rows: tuple[tuple[int, int, int], ...] = ()
    monotone_fixes: int = 0

    def build(self, events: Sequence[Event] | None = None) -> LatencyModel:
        kind = self.model["model"]
        if kind == "constant":
            return ConstantLatency(int(self.model["entry_ns"]), int(self.model["response_ns"]))
        if kind == "intp":
            return IntpOrderLatency(self.rows)
        if kind == "feed":
            if events is None:
                raise ValueError("the feed latency model needs the tape: build(events)")
            return FeedLatency.from_events(events)
        raise ValueError(f"unknown latency model {kind!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "source": self.source,
            "rows": len(self.rows),
            "monotone_fixes": self.monotone_fixes,
        }


def fit_latency(
    order: OrderLatency | None,
    feed: LatencyStats | None = None,
    *,
    min_rows: int = 30,
) -> LatencyFit:
    """Choose the latency model (see the module docstring for the three cases)."""
    if order is not None and len(order.rows) >= min_rows:
        rows: list[tuple[int, int, int]] = []
        fixes = 0
        last_exch = 0
        for req, exch, back in order.rows:
            if exch < last_exch:  # the table needs a non-decreasing exchange clock
                shift = last_exch - exch
                exch, back = last_exch, back + shift
                fixes += 1
            last_exch = exch
            rows.append((req, exch, back))
        return LatencyFit(
            {"model": "intp", "table": "latency.csv"},
            f"{len(rows)} answered orders (empirical table)",
            tuple(rows),
            fixes,
        )
    if order is not None:
        entry = int(order.entry.q50)
        resp = int(order.response.q50)
        if resp < 0:
            entry, resp = entry + resp, 0
        return LatencyFit(
            {"model": "constant", "entry_ns": max(entry, 0), "response_ns": resp},
            f"median of {order.entry.n} answered orders (fewer than {min_rows}: constant)",
        )
    note = "no answered order in the recording: feed latency used as order latency (assumption)"
    if feed is not None:
        note += f", feed p50 {feed.q50:.0f} ns"
    return LatencyFit({"model": "feed", "mul_entry": 1.0, "mul_resp": 1.0}, note)


def latency_csv(rows: Sequence[tuple[int, int, int]]) -> str:
    """The table in the ``req_ts,exch_ts,resp_ts`` CSV that ``IntpOrderLatency.from_csv`` reads."""
    return "req_ts,exch_ts,resp_ts\n" + "".join(f"{a},{b},{c}\n" for a, b, c in rows)


# ---- grid inference -----------------------------------------------------------------------------


def _gcd_decimals(values: Iterable[Decimal]) -> Decimal | None:
    fractions = {Fraction(v) for v in values if v > 0}
    if not fractions:
        return None
    den = reduce(lambda a, b: a * b // gcd(a, b), (f.denominator for f in fractions))
    num = reduce(gcd, (int(f * den) for f in fractions))
    return D(num) / D(den)


def infer_asset(
    events: Iterable[Any], instrument: str | None = None, *, symbol: str = "SIM"
) -> HftAsset:
    """Tick and lot size as the greatest common divisor of the prices and sizes in the stream
    (``BookSnapshot``, ``BookDelta``, ``QuoteTick``, ``TradeTick`` of ``instrument``).  The result
    is the coarsest grid on which every recorded price and size lies, which is exactly the venue's
    grid once a few levels have been seen."""
    prices: set[Decimal] = set()
    sizes: set[Decimal] = set()
    for e in events:
        if instrument is not None and getattr(e, "instrument", instrument) != instrument:
            continue
        if getattr(e, "off_book", False):  # odd lots and put-through: not the book's lot or grid
            continue
        kind = getattr(e, "kind", "")
        if kind == "book":
            for lv in (*e.bids, *e.asks):
                prices.add(lv.price)
                sizes.add(lv.size)
        elif kind == "book_delta":
            prices.add(e.price)
            sizes.add(e.size)
        elif kind == "quote":
            prices.update(p for p in (e.bid, e.ask) if p is not None)
            sizes.update((e.bid_size, e.ask_size))
        elif kind == "trade":
            prices.add(e.price)
            sizes.add(e.size)
    tick = _gcd_decimals(prices)
    lot = _gcd_decimals(sizes)
    if tick is None or lot is None:
        raise ValueError("no prices and sizes in the stream to infer the tick and lot size from")
    return HftAsset(symbol, tick.normalize(), lot.normalize())


# ---- probe orders -------------------------------------------------------------------------------


def probe_intents(
    tape: Sequence[Event],
    asset: HftAsset,
    *,
    horizon_ns: int = 2_000_000_000,
    spacing_ns: int | None = None,
    offsets: Sequence[int] = (0, 1),
    lots: int = 1,
    start_ns: int | None = None,
    max_probes: int = 400,
) -> list[OrderIntent]:
    """Passive probe orders on both sides of the tape's own local book.

    Every ``spacing_ns`` (default ``horizon_ns``) one probe is posted per side and offset: at the
    local best bid minus ``offset`` valid ticks (best ask plus, for sells), good till cancelled and
    cancelled ``horizon_ns`` later.  Probes of one (side, offset) never overlap.  The prices come
    from a pass of the engine over the tape without orders, so the intents can be replayed on any
    tape built from the same events (e.g. the market-by-price projection of a market-by-order
    tape).
    """
    if horizon_ns < 1:
        raise ValueError("horizon_ns must be positive")
    spacing = spacing_ns if spacing_ns is not None else horizon_ns
    bt = HftBacktest(tape, asset, native=False)
    first = bt.start_ts if start_ns is None else start_ns
    last = max(max(e.exch_ts, e.local_ts) for e in tape)
    qty = asset.quantity(lots)
    out: list[OrderIntent] = []
    k = 0
    t = first + spacing
    while t + horizon_ns <= last and len(out) < max_probes * 2 * len(offsets):
        bt.elapse(max(t - bt.now, 0))
        d = bt.depth
        if d.has_bid and d.has_ask:
            for off in offsets:
                bid = asset.step(d.best_bid_tick, -off) if off else d.best_bid_tick
                ask = asset.step(d.best_ask_tick, off) if off else d.best_ask_tick
                if bid >= 1:
                    out.append(
                        OrderIntent(
                            f"b{k}.{off}", 1, qty, t, asset.price(bid), "gtc", t + horizon_ns
                        )
                    )
                out.append(
                    OrderIntent(f"a{k}.{off}", -1, qty, t, asset.price(ask), "gtc", t + horizon_ns)
                )
            k += 1
        t += spacing
    return out


# ---- market-by-order tape with known cancellation placement ------------------------------------


def synthetic_queue_tape(
    seed: int = 0,
    n_events: int = 6000,
    *,
    cancel_bias: float = 0.0,
    levels: int = 4,
    center: int = 1000,
    max_qty: int = 5,
    market_share: float = 0.07,
    mean_gap_ns: int = 2_000_000,
    feed_latency_ns: int = 500_000,
    start_ns: int = 1_000_000_000,
) -> list[Event]:
    """A seeded **market-by-order** tape of one instrument with a *known* cancellation law.

    Bids rest at ``center - 1 - k`` and asks at ``center + 1 + k`` (``k < levels``).  Each step is
    a limit order joining the back of a level (more often near the touch), a cancellation, or a
    market order consuming the best opposite level in time priority.  The cancelled order of a
    level is drawn with weight ``rank ** cancel_bias``, ``rank`` = 1 at the front: ``0`` is uniform
    over the queue, a positive bias cancels the back of the queue more, a negative one the front.
    The tape holds ``ADD`` / ``CANCEL`` / ``FILL`` events (:func:`l2_from_l3` gives the
    market-by-price view of it).
    """
    rng = random.Random(seed)
    bids: dict[int, list[list[int]]] = {center - 1 - k: [] for k in range(levels)}
    asks: dict[int, list[list[int]]] = {center + 1 + k: [] for k in range(levels)}
    book = {1: bids, -1: asks}
    out: list[Event] = []
    oid = 0
    ts = start_ns

    def emit(kind: int, side: int, price: int, qty: int, order_id: int) -> None:
        out.append(Event(kind, ts, ts + feed_latency_ns, side, price, qty, order_id))

    def add(side: int, price: int) -> None:
        nonlocal oid
        oid += 1
        qty = rng.randint(1, max_qty)
        book[side][price].append([oid, qty])
        emit(ev.ADD, side, price, qty, oid)

    for side in (1, -1):  # seed three orders per level
        for price in book[side]:
            for _ in range(3):
                ts += 1000
                add(side, price)
    weights = [1.0 / (1 + k) for k in range(levels)]
    while len(out) < n_events:
        ts += max(1000, int(rng.expovariate(1.0 / mean_gap_ns)))
        r = rng.random()
        add_p = (1.0 - market_share) / 2.0
        if r < add_p:  # limit order at the back of a level
            side = rng.choice((1, -1))
            prices = sorted(book[side], reverse=side > 0)
            k = rng.choices(range(levels), weights)[0]
            if sum(q for _, q in book[side][prices[k]]) < 60:
                add(side, prices[k])
        elif r < 1.0 - market_share:  # cancellation, level drawn by size, order by rank weight
            side = rng.choice((1, -1))
            prices = [p for p in book[side] if book[side][p]]
            if not prices:
                continue
            price = rng.choices(prices, [sum(q for _, q in book[side][p]) for p in prices])[0]
            queue = book[side][price]
            rank = rng.choices(
                range(len(queue)), [(i + 1) ** cancel_bias for i in range(len(queue))]
            )[0]
            order_id, _ = queue.pop(rank)
            emit(ev.CANCEL, side, price, 0, order_id)
        else:  # market order against the best opposite level (and beyond)
            resting = rng.choice((1, -1))  # the side being hit
            want = rng.randint(1, max_qty)
            for price in sorted(book[resting], reverse=resting > 0):
                queue = book[resting][price]
                while queue and want > 0:
                    order_id, qty = queue[0]
                    done = min(qty, want)
                    want -= done
                    emit(ev.FILL, resting, price, done, order_id)
                    if done == qty:
                        queue.pop(0)
                    else:
                        queue[0][1] = qty - done
                if want <= 0:
                    break
        # keep the book from emptying: refill an empty best level
        for side in (1, -1):
            if not any(book[side][p] for p in book[side]):
                ts += 1000
                add(side, sorted(book[side], reverse=side > 0)[0])
    return out


def l2_from_l3(events: Iterable[Event]) -> list[Event]:
    """The market-by-price view of a market-by-order tape: one ``DEPTH`` event with the new level
    total per ``ADD`` / ``CANCEL`` / ``MODIFY`` / ``FILL``, and a ``TRADE`` (aggressor opposite the
    resting side) before the depth update of every ``FILL``."""
    orders: dict[int, list[int]] = {}
    totals: dict[tuple[int, int], int] = defaultdict(int)
    out: list[Event] = []
    for e in events:
        if e.kind == ev.ADD:
            orders[e.order_id] = [e.side, e.price, e.qty]
            totals[(e.side, e.price)] += e.qty
            out.append(
                ev.depth_event(e.exch_ts, e.local_ts, e.side, e.price, totals[(e.side, e.price)])
            )
        elif e.kind == ev.CANCEL:
            info = orders.pop(e.order_id, None)
            if info is None:
                continue
            side, price, qty = info
            totals[(side, price)] -= qty
            out.append(ev.depth_event(e.exch_ts, e.local_ts, side, price, totals[(side, price)]))
        elif e.kind == ev.FILL:
            info = orders.get(e.order_id)
            if info is None:
                continue
            side, price, qty = info
            done = min(e.qty, qty)
            if done >= qty:
                del orders[e.order_id]
            else:
                info[2] = qty - done
            out.append(ev.trade_event(e.exch_ts, e.local_ts, -side, price, done))
            totals[(side, price)] -= done
            out.append(ev.depth_event(e.exch_ts, e.local_ts, side, price, totals[(side, price)]))
        elif e.kind == ev.MODIFY:
            info = orders.get(e.order_id)
            if info is None:
                continue
            side, price, qty = info
            totals[(side, price)] -= qty
            out.append(ev.depth_event(e.exch_ts, e.local_ts, side, price, totals[(side, price)]))
            orders[e.order_id] = [side, e.price, e.qty]
            totals[(side, e.price)] += e.qty
            out.append(
                ev.depth_event(e.exch_ts, e.local_ts, side, e.price, totals[(side, e.price)])
            )
        else:
            out.append(e)
    return out


def is_l3(events: Sequence[Event]) -> bool:
    """Whether the tape carries market-by-order events."""
    return any(e.kind in (ev.ADD, ev.CANCEL, ev.MODIFY, ev.FILL) for e in events)


# ---- queue model selection ----------------------------------------------------------------------


def default_candidates() -> list[dict[str, Any]]:
    """The candidate queue models; the order is the tie-break, so it starts with the pessimistic
    bound and an ambiguity resolves conservatively."""
    out: list[dict[str, Any]] = [{"model": "risk_averse"}, {"model": "front"}]
    powers = (1.0, 2.0, 0.5, 3.0, 4.0, 0.7, 1.4, 2.8, 5.7, 0.35, 0.25)  # about a sqrt(2) grid
    out += [{"model": "prob", "fn": "power", "n": n} for n in powers]
    out += [{"model": "prob", "fn": "power2", "n": n} for n in (1.0, 2.0)]
    out += [{"model": "prob", "fn": "power3", "n": 2.0}]
    out += [{"model": "prob", "fn": "log"}, {"model": "prob", "fn": "log2"}]
    return out


def _label(spec: dict[str, Any]) -> str:
    if spec["model"] != "prob":
        return str(spec["model"])
    return f"prob:{spec['fn']}" + (f"({spec['n']:g})" if "n" in spec else "")


@dataclass(frozen=True, slots=True)
class ModelScore:
    spec: dict[str, Any]
    loss: float
    fill_rate: float
    mean_fill_ns: float | None
    bias: float  # mean signed (candidate - truth) censored fill time over the horizon
    by_queue_ahead: dict[str, float] = field(default_factory=dict)
    signature: int = 0  # hash of the censored fill times: equal means indistinguishable here

    @property
    def label(self) -> str:
        return _label(self.spec)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.label,
            "spec": self.spec,
            "loss": self.loss,
            "fill_rate": self.fill_rate,
            "mean_fill_ns": self.mean_fill_ns,
            "bias": self.bias,
            "loss_by_queue_ahead": self.by_queue_ahead,
        }


@dataclass(frozen=True, slots=True)
class QueueFit:
    """Result of :func:`fit_queue`; ``spec`` goes to ``HftBacktest(queue=...)``."""

    spec: dict[str, Any]
    mode: str
    identified: bool
    probes: int
    truth_fill_rate: float | None
    scores: tuple[ModelScore, ...]
    notes: str = ""
    equivalent: tuple[str, ...] = ()
    """Candidates that predict the winner's fills on every probe: the data cannot separate them."""

    @property
    def label(self) -> str:
        return _label(self.spec)

    @property
    def best(self) -> ModelScore:
        return next(s for s in self.scores if s.spec == self.spec)

    def to_dict(self) -> dict[str, Any]:
        return {
            "spec": self.spec,
            "label": self.label,
            "mode": self.mode,
            "identified": self.identified,
            "probes": self.probes,
            "truth_fill_rate": self.truth_fill_rate,
            "notes": self.notes,
            "equivalent": list(self.equivalent),
            "scores": [s.to_dict() for s in self.scores],
        }


def _first_fill_delay(run: SimRun, intents: Sequence[OrderIntent]) -> dict[str, int | None]:
    out: dict[str, int | None] = {}
    for i in intents:
        so = run.orders[i.client_order_id]
        out[i.client_order_id] = so.fills[0].exch_ts - i.submit_ts if so.fills else None
    return out


def _front_ahead(run: SimRun) -> dict[str, float]:
    rows = {r[0]: r for r in run.result.orders}
    return {
        c: float(rows[o.order_id][11]) if o.order_id in rows else 0.0 for c, o in run.orders.items()
    }


def _score(
    spec: dict[str, Any],
    run: SimRun,
    intents: Sequence[OrderIntent],
    truth: dict[str, int | None],
    default_horizon_ns: int,
) -> ModelScore:
    delays = _first_fill_delay(run, intents)
    ahead = _front_ahead(run)
    errs: list[float] = []
    signed: list[float] = []
    censored: list[int] = []
    fills = 0
    times: list[int] = []
    pairs: list[tuple[float, float]] = []
    for i in intents:
        horizon = default_horizon_ns if i.cancel_ts is None else max(i.cancel_ts - i.submit_ts, 1)
        m = delays[i.client_order_id]
        t = truth[i.client_order_id]
        cm = horizon if m is None else min(m, horizon)
        ct = horizon if t is None else min(t, horizon)
        censored.append(cm)
        errs.append(abs(cm - ct) / horizon)
        signed.append((cm - ct) / horizon)
        if m is not None:
            fills += 1
            times.append(m)
        pairs.append((ahead[i.client_order_id], errs[-1]))
    by_pos: dict[str, float] = {}
    if len(pairs) >= 6:
        pairs.sort()
        third = len(pairs) // 3
        for name, chunk in (
            ("low", pairs[:third]),
            ("mid", pairs[third : 2 * third]),
            ("high", pairs[2 * third :]),
        ):
            by_pos[name] = statistics.fmean(e for _, e in chunk)
    return ModelScore(
        spec,
        statistics.fmean(errs) if errs else 0.0,
        fills / len(intents) if intents else 0.0,
        statistics.fmean(times) if times else None,
        statistics.fmean(signed) if signed else 0.0,
        by_pos,
        hash(tuple(censored)),
    )


def fit_queue(
    tape: Sequence[Event],
    asset: HftAsset,
    *,
    orders: Sequence[RealOrder] | None = None,
    latency: LatencyModel | None = None,
    exchange: Any = None,
    candidates: Sequence[dict[str, Any]] | None = None,
    horizon_ns: int = 2_000_000_000,
    spacing_ns: int | None = None,
    offsets: Sequence[int] = (0, 1),
    max_probes: int = 200,
    refine: bool = True,
) -> QueueFit:
    """Pick the queue model and parameter that best predicts when resting orders fill.

    ``mode`` is chosen by what is available: a market-by-order ``tape`` gives ``"l3"``, real
    ``orders`` (resting limit orders of a recording of the same market) give ``"fills"`` (the
    real orders take precedence on an L2 tape), otherwise ``"bracket"``.  See the module
    docstring for the estimator.  ``latency`` is the order latency the replays use (default: no
    latency, which is right for probes judged against a truth built with the same latency).
    """
    with _QUEUE:
        lat = latency if latency is not None else ConstantLatency(0, 0)
        cands = [dict(c) for c in (candidates if candidates is not None else default_candidates())]
        l3 = is_l3(tape)
        truth: dict[str, int | None]
        if orders:
            mode = "fills"
            resting = [o for o in orders if o.intent.price is not None and o.intent.tif != "ioc"]
            intents = [o.intent for o in resting]
            truth = {
                o.intent.client_order_id: (
                    o.fills[0].exch_ts - o.intent.submit_ts if o.fills else None
                )
                for o in resting
            }
            replay_tape = l2_from_l3(tape) if l3 else list(tape)
        elif l3:
            mode = "l3"
            replay_tape = l2_from_l3(tape)
            intents = probe_intents(
                replay_tape,
                asset,
                horizon_ns=horizon_ns,
                spacing_ns=spacing_ns,
                offsets=offsets,
                max_probes=max_probes,
            )
            run = replay_intents(tape, asset, intents, latency=lat, queue="l3", exchange=exchange)
            truth = _first_fill_delay(run, intents)
        else:
            mode = "bracket"
            replay_tape = list(tape)
            intents = probe_intents(
                replay_tape,
                asset,
                horizon_ns=horizon_ns,
                spacing_ns=spacing_ns,
                offsets=offsets,
                max_probes=max_probes,
            )
            truth = {}
        if not intents:
            raise ValueError(
                "no probe orders could be placed: the tape is too short or has no book"
            )

        def run_one(spec: dict[str, Any]) -> tuple[SimRun, dict[str, int | None]]:
            run = replay_intents(
                replay_tape, asset, intents, latency=lat, queue=spec, exchange=exchange
            )
            return run, _first_fill_delay(run, intents)

        if mode == "bracket":
            scores = []
            for spec in cands:
                _, delays = run_one(spec)
                times = [d for d in delays.values() if d is not None]
                scores.append(
                    ModelScore(
                        spec,
                        0.0,
                        len(times) / len(delays),
                        statistics.fmean(times) if times else None,
                        0.0,
                    )
                )
            return QueueFit(
                {"model": "risk_averse"},
                mode,
                False,
                len(intents),
                None,
                tuple(scores),
                "no observed outcome: the tape alone cannot place cancellations in the queue; "
                "front is the optimistic and risk_averse the pessimistic bound of the fill rate. "
                "Provide real resting orders (orders=) or a market-by-order tape to identify it.",
            )

        scored: dict[str, ModelScore] = {}

        def evaluate(spec: dict[str, Any]) -> ModelScore:
            key = json.dumps(spec, sort_keys=True)
            if key not in scored:
                run, _ = run_one(spec)
                scored[key] = _score(spec, run, intents, truth, horizon_ns)
            return scored[key]

        for spec in cands:
            evaluate(spec)
        if refine:
            best = min(scored.values(), key=lambda s: s.loss)
            if best.loss > 0 and best.spec.get("model") == "prob" and "n" in best.spec:
                n = float(best.spec["n"])
                step = 2**0.5
                for _ in range(3):
                    for cand_n in (n / step, n * step):
                        evaluate({**best.spec, "n": round(cand_n, 4)})
                    new_best = min(scored.values(), key=lambda s: s.loss)
                    if new_best.spec == best.spec:
                        step = step**0.5
                    best = new_best
                    n = float(best.spec["n"])
        ordered = list(scored.values())
        winner = min(ordered, key=lambda s: s.loss)  # min() keeps the first of equal losses
        truth_rate = sum(1 for v in truth.values() if v is not None) / len(truth)
        diag.gauge(__name__, "queue_fit_loss", winner.loss)
        same = tuple(s.label for s in ordered if s.signature == winner.signature)
        identified = len(same) < len(ordered)
        return QueueFit(
            winner.spec,
            mode,
            identified,
            len(intents),
            truth_rate,
            tuple(ordered),
            "estimated against "
            + ("exact market-by-order fills" if mode == "l3" else "recorded fills")
            + ("" if identified else "; every candidate predicts the same fills on this data"),
            same,
        )


# ---- fees ---------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FeeFit:
    maker_bps: Decimal
    taker_bps: Decimal
    maker_fills: int
    taker_fills: int
    nearest_tier: str | None = None
    tier_distance_bps: Decimal | None = None

    def fee_model(self) -> FeeModel:
        return FeeModel(maker_bps=self.maker_bps, taker_bps=self.taker_bps)

    def to_dict(self) -> dict[str, Any]:
        return {
            "maker_bps": str(self.maker_bps),
            "taker_bps": str(self.taker_bps),
            "maker_fills": self.maker_fills,
            "taker_fills": self.taker_fills,
            "nearest_tier": self.nearest_tier,
            "tier_distance_bps": None
            if self.tier_distance_bps is None
            else str(self.tier_distance_bps),
        }


def fit_fees(
    orders: Sequence[RealOrder],
    schedule: FeeSchedule | Sequence[FeeSchedule] | None = None,
    *,
    multiplier: Decimal,
) -> FeeFit | None:
    """Effective maker/taker bps of the recorded fills (median of ``fee / notional``, with the
    contract ``multiplier`` of the asset in the notional) and the nearest tier (smallest sum of
    absolute bps differences) of ``schedule``.  ``None`` without fills."""
    with _FEES:
        fills = [f for o in orders for f in o.fills]
        if not fills:
            return None
        model = implied_fee_model(orders, multiplier=multiplier)
        nearest = None
        dist: Decimal | None = None
        schedules = (
            []
            if schedule is None
            else ([schedule] if isinstance(schedule, FeeSchedule) else list(schedule))
        )
        for sch in schedules:
            for tier in sch.tiers:
                d = abs(tier.maker_bps - model.maker_bps) + abs(tier.taker_bps - model.taker_bps)
                if dist is None or d < dist:
                    nearest, dist = f"{sch.venue} {sch.product}: {tier.name}", d
        return FeeFit(
            model.maker_bps,
            model.taker_bps,
            sum(1 for f in fills if f.liquidity == "maker"),
            sum(1 for f in fills if f.liquidity == "taker"),
            nearest,
            dist,
        )


def tier_of(fit: FeeFit, tiers: Sequence[FeeTier]) -> FeeTier:
    """The tier closest to a fitted fee."""
    return min(
        tiers, key=lambda t: abs(t.maker_bps - fit.maker_bps) + abs(t.taker_bps - fit.taker_bps)
    )


# ---- the calibrated settings --------------------------------------------------------------------


@dataclass(slots=True)
class CalibratedHft:
    """Settings calibrated from one recording.

    ``latency``, ``queue`` and ``fees`` plug straight into the engine::

        cal = calibrate(events, asset)
        bt = HftBacktest(tape, asset, **cal.backtest_kwargs(tape))
    """

    instrument: str | None
    feed: dict[str, LatencyStats]
    order: OrderLatency | None
    latency: LatencyFit
    queue: QueueFit | None
    fees: FeeFit | None = None
    notes: list[str] = field(default_factory=list)

    def backtest_kwargs(self, tape: Sequence[Event] | None = None) -> dict[str, Any]:
        """``latency=``, ``queue=`` (and ``fees=`` when fitted) for :class:`HftBacktest`."""
        out: dict[str, Any] = {"latency": self.latency.build(tape)}
        if self.queue is not None:
            out["queue"] = make_queue(dict(self.queue.spec))
        if self.fees is not None:
            out["fees"] = self.fees.fee_model()
        return out

    def config(self, latency_table: str | None = None) -> dict[str, Any]:
        """The ``latency`` / ``queue`` / ``fees`` sections of a ``vietquant hft run`` config.

        An empirical latency table must be written with :func:`latency_csv` (:meth:`save` does);
        ``latency_table`` names that file."""
        latency = dict(self.latency.model)
        if latency["model"] == "intp":
            latency["table"] = latency_table or latency["table"]
        cfg: dict[str, Any] = {"latency": latency}
        if self.queue is not None:
            cfg["queue"] = dict(self.queue.spec)
        if self.fees is not None:
            cfg["fees"] = {
                "maker_bps": str(self.fees.maker_bps),
                "taker_bps": str(self.fees.taker_bps),
            }
        return cfg

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "instrument": self.instrument,
            "feed_latency": {k: v.to_dict() for k, v in self.feed.items()},
            "order_latency": None if self.order is None else self.order.to_dict(),
            "latency": self.latency.to_dict(),
            "queue": None if self.queue is None else self.queue.to_dict(),
            "fees": None if self.fees is None else self.fees.to_dict(),
            "config": self.config(),
            "notes": self.notes,
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def save(self, directory: str | Path) -> list[Path]:
        """Write ``calibration.json`` (and ``latency.csv`` for a table model); returns the paths."""
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        paths = []
        if self.latency.model["model"] == "intp":
            table = out / "latency.csv"
            table.write_text(latency_csv(self.latency.rows), encoding="utf-8")
            paths.append(table)
        main = out / "calibration.json"
        main.write_text(self.to_json(), encoding="utf-8")
        return [main, *paths]

    def report(self) -> str:
        lines = [f"calibration of {self.instrument or 'tape'}"]
        for key, st in self.feed.items():
            if "/" in key:
                continue
            lines.append(
                f"feed latency {key}: n={st.n} min={st.min / 1e6:.3f} ms p50={st.q50 / 1e6:.3f} ms"
                f" p90={st.q90 / 1e6:.3f} ms p99={st.q99 / 1e6:.3f} ms p99.9={st.q999 / 1e6:.3f} ms"
                f" max={st.max / 1e6:.3f} ms"
                + (
                    f" NEGATIVE LAG: {st.negative} events stamped after they arrived, the local"
                    " clock is behind the venue's"
                    if st.negative
                    else ""
                )
            )
        if self.order is not None:
            o = self.order
            lines.append(
                f"order latency: {o.entry.n} answered orders, entry p50={o.entry.q50 / 1e6:.3f} ms"
                f" response p50={o.response.q50 / 1e6:.3f} ms"
                f" round trip p99={o.round_trip.q99 / 1e6:.3f} ms"
            )
        lines.append(f"latency model: {json.dumps(self.latency.model)}  [{self.latency.source}]")
        if self.queue is not None:
            q = self.queue
            lines.append(
                f"queue model: {q.label}  [{q.mode},"
                f" {'identified' if q.identified else 'NOT identified'},"
                f" {q.probes} probes]"
            )
            shown = sorted(q.scores, key=lambda s: s.loss)[:8]
            shown += [s for s in q.scores if s.label in ("front", "risk_averse") and s not in shown]
            for s in shown:
                lines.append(
                    f"  {s.label:18} loss {s.loss:.4f}  fill rate {s.fill_rate:.3f}"
                    f"  mean fill {_ms(s.mean_fill_ns):>9}"
                    f"  bias {s.bias:+.3f}"
                )
            if len(shown) < len(q.scores):
                lines.append(f"  ... {len(q.scores) - len(shown)} more candidates in the JSON")
            if q.notes:
                lines.append(f"  note: {q.notes}")
        if self.fees is not None:
            f = self.fees
            lines.append(
                f"fees: maker {f.maker_bps} bp ({f.maker_fills} fills), taker {f.taker_bps} bp"
                f" ({f.taker_fills} fills)"
                + (f"; nearest tier {f.nearest_tier}" if f.nearest_tier else "")
            )
        lines.extend(f"note: {n}" for n in self.notes)
        return "\n".join(lines) + "\n"


def _ms(ns: float | None) -> str:
    return "-" if ns is None else f"{ns / 1e6:.1f} ms"


def calibrate(
    events: Iterable[Any],
    asset: HftAsset | None = None,
    *,
    instrument: str | None = None,
    fee_schedules: FeeSchedule | Sequence[FeeSchedule] | None = None,
    horizon_ns: int = 2_000_000_000,
    queue: bool = True,
    min_order_rows: int = 30,
    max_probes: int = 200,
) -> CalibratedHft:
    """Calibrate feed latency, order latency, queue model and fees from runtime ``events``.

    ``events`` is a recorder/lake stream (market data plus, if the recording has them,
    ``OrderEvent`` / ``FillEvent``) or an hft tape.  ``asset`` defaults to the grid inferred from
    the data (:func:`infer_asset`).  The queue model is fitted against real resting orders when
    the recording has them, else it is reported as unidentified (see :func:`fit_queue`).
    """
    from vietquant.hft.data import events_from_runtime

    with _ALL:
        stream = list(events)
        tape_input = bool(stream) and isinstance(stream[0], Event)
        feed = feed_latency(
            stream
            if tape_input or instrument is None
            else [e for e in stream if getattr(e, "instrument", instrument) == instrument]
        )
        notes: list[str] = []
        if tape_input:
            tape = list(stream)
            orders: list[RealOrder] = []
        else:
            if asset is None:
                asset = infer_asset(stream, instrument)
                notes.append(
                    f"tick {asset.tick_size} and lot {asset.lot_size} inferred from the data"
                )
            tape = events_from_runtime(stream, asset, instrument=instrument)
            orders = orders_from_events(stream, instrument=instrument)
        if asset is None:
            raise ValueError("an hft tape needs its asset (tick and lot size)")
        order = order_latency(orders) if orders else None
        feed_key = instrument if instrument in feed else next(iter(feed), None)
        lat = fit_latency(order, feed.get(feed_key) if feed_key else None, min_rows=min_order_rows)
        qfit = None
        if queue and tape:
            replay_lat = lat.build(tape) if lat.model["model"] != "feed" else None
            try:
                qfit = fit_queue(
                    tape,
                    asset,
                    orders=orders or None,
                    latency=replay_lat,
                    horizon_ns=horizon_ns,
                    max_probes=max_probes,
                )
            except ValueError as exc:
                notes.append(f"queue model not fitted: {exc}")
        fees = fit_fees(orders, fee_schedules, multiplier=asset.multiplier) if orders else None
        skewed = {k: st for k, st in feed.items() if "/" not in k and st.negative}
        for key, st in skewed.items():
            notes.append(
                f"feed latency {key}: the local clock is behind the venue's (minimum lag "
                f"{st.min / 1e6:.3f} ms, {st.negative} of {st.n} events negative); a replay "
                "raises those local stamps to the exchange stamp, so fix the clock (NTP/PTP) "
                "before trusting latency-sensitive results"
            )
        if order is not None and not order.venue_clock:
            notes.append(
                "ts_event == ts_init on every order event: entry/response cannot be separated"
            )
        return CalibratedHft(instrument, feed, order, lat, qfit, fees, notes)


def load_calibration(path: str | Path) -> dict[str, Any]:
    """Engine settings from a ``calibration.json`` written by :meth:`CalibratedHft.save`.

    Returns a dict with ``latency`` (a ``LatencyModel``), ``queue`` (a ``QueueModel``) and ``fees``
    (a ``FeeModel``), each ``None`` when the file has none.  An empirical latency table is read
    from the ``latency.csv`` next to the file; a ``feed`` latency model (it needs the tape) comes
    back as ``None``.
    """
    file = Path(path)
    data = json.loads(file.read_text(encoding="utf-8"))
    if data.get("schema") != SCHEMA:
        raise ValueError(f"{file} is not a {SCHEMA} file")
    cfg = data["config"]
    latency: LatencyModel | None = None
    model = cfg["latency"]
    if model["model"] == "constant":
        latency = ConstantLatency(int(model["entry_ns"]), int(model["response_ns"]))
    elif model["model"] == "intp":
        latency = IntpOrderLatency.from_csv(file.parent / Path(model["table"]).name)
    fees = cfg.get("fees")
    return {
        "latency": latency,
        "queue": make_queue(dict(cfg["queue"])) if cfg.get("queue") else None,
        "fees": None
        if fees is None
        else FeeModel(maker_bps=D(fees["maker_bps"]), taker_bps=D(fees["taker_bps"])),
    }
