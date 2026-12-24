"""Glue between :class:`~vietquant.hft.engine.HftBacktest` and the optional Rust replay core.

The core (``rust/vietquant-core/src/hft.rs``) replays the feed, matches resting orders and runs the
queue models natively; everything the strategy touches stays Python.  The core hands back flat
records (responses to the strategy, exchange fills, equity probes, order-log rows, local trade
prints) that :func:`run` applies in order, so ``Decimal`` fees, cash and positions are computed
by the same Python code as in the reference engine and results are identical.

Native is used when the module is built (``maturin develop --release -m
rust/vietquant-core/Cargo.toml``), ``VIETQUANT_NATIVE`` is not ``0`` and the run only needs
what the core implements: market-by-price events, :class:`~vietquant.hft.queue.RiskAverseQueue`,
:class:`~vietquant.hft.queue.FrontQueue`, :class:`~vietquant.hft.queue.StrictCrossQueue` or a
:class:`~vietquant.hft.queue.ProbQueue` built from the stock power/log functions,
:class:`~vietquant.hft.exchange.NoPartialFill` / :class:`~vietquant.hft.exchange.PartialFill` and
:class:`~vietquant.hft.latency.ConstantLatency`.  Anything else runs in Python, and
``HftBacktest.native_reason`` says why.  Pass ``native=False`` to force the reference engine or
``native=True`` to fail instead of falling back.
"""

from __future__ import annotations

import sys
import warnings
from decimal import Decimal
from typing import TYPE_CHECKING, Any

from vietquant.hft.exchange import NoPartialFill, PartialFill
from vietquant.hft.latency import ConstantLatency
from vietquant.hft.orders import Fill, Order, OrderType, Request, Status, TimeInForce
from vietquant.hft.queue import FrontQueue, ProbQueue, RiskAverseQueue, StrictCrossQueue

if TYPE_CHECKING:
    from vietquant.hft.asset import HftAsset
    from vietquant.hft.engine import HftBacktest

# mirrors ``REASONS`` in hft.rs
REASONS = (
    "",
    "rejected on entry",
    "duplicate order id",
    "no liquidity for market order",
    "post-only order would cross",
    "not marketable",
    "fill-or-kill not fully fillable",
    "remainder not executable",
)
_STATUS = tuple(Status)
_RISK_AVERSE, _FRONT, _STRICT, _PROB = range(4)
_SIMPLE_QUEUES: dict[type, int] = {
    RiskAverseQueue: _RISK_AVERSE,
    FrontQueue: _FRONT,
    StrictCrossQueue: _STRICT,
}


def unsupported(bt: HftBacktest) -> str | None:
    """Why the native core cannot run ``bt`` as configured (``None`` when it can)."""
    if type(bt.latency) is not ConstantLatency:
        return f"latency model {type(bt.latency).__name__} is not constant"
    if bt._l3:
        return "market-by-order queue models run in Python"
    if type(bt.exchange) not in (NoPartialFill, PartialFill):
        return f"exchange model {type(bt.exchange).__name__} is custom"
    q = type(bt.queue)
    if q in _SIMPLE_QUEUES:
        return None
    if q is ProbQueue and getattr(bt.queue.prob, "native_spec", None) is not None:  # type: ignore[attr-defined]
        return None
    return f"queue model {q.__name__} (or its probability function) is custom"


def build_core(
    bt: HftBacktest, tape: list[Any], record_interval_ns: int | None, *, required: bool
) -> tuple[Any | None, str | None]:
    """``(core, None)`` with the native core for ``bt``, or ``(None, reason)`` to use the Python
    engine (``ValueError`` with the reason if ``required``).  An installed core of another
    protocol also warns (``RuntimeWarning``) when the choice is automatic."""
    from vietquant import _native

    reason = unsupported(bt)
    if reason is None:
        try:
            _native.load()
        except _native.ProtocolMismatch as exc:
            reason = str(exc)
            if not required:
                warnings.warn(reason, RuntimeWarning, stacklevel=3)
        except ImportError as exc:
            reason = str(exc)
    if reason is None:
        q = bt.queue
        spec = (_SIMPLE_QUEUES.get(type(q), _PROB), 0, 1.0)
        if type(q) is ProbQueue:
            code, n = q.prob.native_spec  # type: ignore[attr-defined]
            spec = (_PROB, code, float(n))
        imp = bt._imp
        impact = (
            None
            if imp is None
            else (
                imp.consume,
                -1 if imp.recovery_ns is None else imp.recovery_ns,
                imp.shift_ticks_per_lot,
                float(imp.decay_ns),
                imp.visible,
            )
        )
        try:
            core = _native.make_hft_core(
                tape,
                queue_kind=spec[0],
                prob_fn=spec[1],
                prob_n=spec[2],
                partial=bool(bt._partial),
                cap=bool(bt._cap),
                entry_ns=bt.latency.entry_ns,  # type: ignore[attr-defined]
                resp_ns=bt.latency.response_ns,  # type: ignore[attr-defined]
                record_interval=record_interval_ns,
                impact=impact,
            )
        except (ValueError, TypeError, OverflowError) as exc:
            reason = str(exc)
        else:
            return core, None
    if required:
        raise ValueError(f"native=True but the native HFT core cannot be used: {reason}")
    return None, reason


class NativeDepth:
    """Read-only view of one book (strategy-visible ``local`` or exchange) inside the core,
    with the read API of :class:`~vietquant.hft.depth.Depth`.  ``bids`` / ``asks`` return
    copies."""

    __slots__ = ("_core", "_local", "asset", "lot_size", "tick_size")

    def __init__(self, core: Any, local: bool, asset: HftAsset) -> None:
        self._core = core
        self._local = local
        self.asset = asset
        self.tick_size = asset.tick_size
        self.lot_size = asset.lot_size

    @property
    def best_bid(self) -> int:
        return self._core.depth_best(self._local)[0]  # type: ignore[no-any-return]

    @property
    def best_ask(self) -> int:
        return self._core.depth_best(self._local)[1]  # type: ignore[no-any-return]

    best_bid_tick = best_bid
    best_ask_tick = best_ask

    @property
    def has_bid(self) -> bool:
        return self._core.depth_best(self._local)[2] > 0  # type: ignore[no-any-return]

    @property
    def has_ask(self) -> bool:
        return self._core.depth_best(self._local)[3] > 0  # type: ignore[no-any-return]

    @property
    def bids(self) -> dict[int, int]:
        return dict(self._core.depth_levels(self._local, 1, sys.maxsize))

    @property
    def asks(self) -> dict[int, int]:
        return dict(self._core.depth_levels(self._local, -1, sys.maxsize))

    @property
    def best_bid_price(self) -> Decimal | None:
        bid, _, nb, _ = self._core.depth_best(self._local)
        return bid * self.tick_size if nb else None

    @property
    def best_ask_price(self) -> Decimal | None:
        _, ask, _, na = self._core.depth_best(self._local)
        return ask * self.tick_size if na else None

    @property
    def mid_price(self) -> Decimal | None:
        bid, ask, nb, na = self._core.depth_best(self._local)
        if not (nb and na):
            return None
        return (bid + ask) * self.tick_size / 2

    @property
    def spread_ticks(self) -> int | None:
        bid, ask, nb, na = self._core.depth_best(self._local)
        return ask - bid if nb and na else None

    def bid_qty_at_tick(self, tick: int) -> int:
        return self._core.depth_qty(self._local, 1, tick)  # type: ignore[no-any-return]

    def ask_qty_at_tick(self, tick: int) -> int:
        return self._core.depth_qty(self._local, -1, tick)  # type: ignore[no-any-return]

    def bid_levels(self, n: int = 10) -> list[tuple[int, int]]:
        return self._core.depth_levels(self._local, 1, n)  # type: ignore[no-any-return]

    def ask_levels(self, n: int = 10) -> list[tuple[int, int]]:
        return self._core.depth_levels(self._local, -1, n)  # type: ignore[no-any-return]

    def to_ticks(self, price: Decimal) -> int:
        return self.asset.to_ticks(price)


def latency_list(core: Any, value: int, which: int) -> list[int]:
    """Constant-latency sample list (``which`` 0 entry, 1 response) as the Python engine keeps."""
    counts = core.counts()
    return [value] * counts[which]


def resting_orders(core: Any) -> dict[int, Order]:
    """Snapshot of the orders resting on the exchange, in resting order."""
    out: dict[int, Order] = {}
    for ints, floats in core.x_orders():
        (oid, side, price, qty, leaves, tif, otype, status, exec_qty, traded) = ints[:10]
        o = Order(oid, side, price, qty, TimeInForce(tif), OrderType(otype), ints[13])
        o.leaves = leaves
        o.status = _STATUS[status]
        o.exec_qty = exec_qty
        o.traded_value = traded
        o.last_price, o.last_qty, o.last_maker = ints[10], ints[11], bool(ints[12])
        o.exch_ts, o.rest_ts, o.first_fill_ts, o.final_ts = ints[14:18]
        o.seq = ints[18]
        o.reason = REASONS[ints[19]]
        o.front, o.cum_trade, o.front0 = floats
        out[oid] = o
    return out


def run(bt: HftBacktest, until: int, stop_feed: bool, stop_resp: int, stop_any: bool) -> bool:
    """Advance the core and apply what it produced; the native ``HftBacktest._run``."""
    hit, count, now, resps, xrecs, logs, trades, rejects, lost = bt._core.run(  # type: ignore[attr-defined]
        until, stop_feed, stop_resp, stop_any
    )
    bt.events_processed += count
    if now >= 0:
        bt.now = now
    bt.counters["cancel_rejects"] = rejects
    bt.counters["cancel_races_lost"] = lost
    if xrecs:
        _apply_exchange(bt, xrecs)
    if resps:
        _apply_responses(bt, resps)
    if logs:
        bt.order_log.extend(logs)
    if trades:
        bt.last_trades.extend(trades)
    return bool(hit)


def record_until(bt: HftBacktest, t: int) -> None:
    _apply_exchange(bt, bt._core.record_until(t))  # type: ignore[attr-defined]


def _apply_exchange(bt: HftBacktest, rec: list[int]) -> None:
    state, fees, tlm, fills = bt.x_state, bt.fees, bt._tlm, bt.fills
    for i in range(0, len(rec), 7):
        kind = rec[i]
        if kind == 0:
            _, ts, oid, side, price, qty, maker = rec[i : i + 7]
            notional = price * qty * tlm
            fee = fees.fee(side, notional, qty, bool(maker))
            state.apply_fill(side, notional, qty, fee)
            fills.append(Fill(ts, oid, side, price, qty, bool(maker), fee))
        elif kind == 1:
            if rec[i + 3] and rec[i + 4]:
                bt._last_mid = (rec[i + 1] + rec[i + 2]) * bt.asset.tick_size / 2
        else:
            bt.samples.append((rec[i + 1], state.position, state.balance, bt._last_mid))


def _apply_responses(bt: HftBacktest, rec: list[int]) -> None:
    orders, state, fees, tlm = bt.orders, bt.l_state, bt.fees, bt._tlm
    for i in range(0, len(rec), 15):
        (kind, oid, status, leaves, exec_qty, traded, price, qty, last_price, last_qty) = rec[
            i : i + 10
        ]
        local = orders.get(oid)
        if local is None:
            continue
        if kind == 2:
            local.req = Request.NONE
            continue
        maker, exch_ts, seq, reason, side = rec[i + 10 : i + 15]
        if seq >= local.seq:
            local.status = _STATUS[status]
            local.leaves = leaves
            local.exec_qty = exec_qty
            local.traded_value = traded
            local.price = price
            local.qty = qty
            local.last_price = last_price
            local.last_qty = last_qty
            local.last_maker = bool(maker)
            local.exch_ts = exch_ts
            local.seq = seq
            local.reason = REASONS[reason]
        if kind == 1:
            notional = last_price * last_qty * tlm
            fee = fees.fee(side, notional, last_qty, bool(maker))
            state.apply_fill(side, notional, last_qty, fee)
            if local.status is Status.FILLED and local.req == Request.MODIFY:
                local.req = Request.NONE  # a modify that crossed fills at once: no ack follows
        elif local.req != Request.CANCEL or local.status is Status.CANCELED:
            local.req = Request.NONE  # (see HftBacktest._l_response)


__all__ = ["NativeDepth", "build_core", "resting_orders", "run", "unsupported"]
