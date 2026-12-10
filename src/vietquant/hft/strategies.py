"""Reference strategies for the HFT backtester (also what ``vietquant hft run`` drives)."""

from __future__ import annotations

import importlib
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from vietquant.hft.engine import HftBacktest
from vietquant.hft.orders import Request, TimeInForce


@dataclass(slots=True)
class MarketMaker:
    """Two-sided inventory-skewed quoter.

    Every ``interval_ns`` of local time it quotes ``qty_lots`` at ``mid - skew - half`` and
    ``mid + skew + half`` (ticks; ``skew = skew_ticks_per_lot * position``), snapped passively to
    the grid, and keeps at most one live order per side: a quote whose target price moved is
    cancelled and replaced under a fresh id.  Quoting a side stops at ``max_position`` lots.
    ``post_only`` sends GTX orders so a quote that would cross is rejected instead of taking.
    Only the strategy's local view (depth, position) is used.
    """

    half_spread_ticks: float = 2.0
    qty_lots: int = 1
    max_position: int = 5
    interval_ns: int = 100_000_000
    skew_ticks_per_lot: float = 0.5
    post_only: bool = True

    def __call__(self, bt: HftBacktest) -> None:
        tif = TimeInForce.GTX if self.post_only else TimeInForce.GTC
        live: dict[int, int] = {}  # side -> order id
        next_id = 1
        while bt.elapse(self.interval_ns):
            d = bt.depth
            if not (d.has_bid and d.has_ask):
                continue
            mid = (d.best_bid_tick + d.best_ask_tick) / 2.0
            skew = self.skew_ticks_per_lot * bt.position
            bid = int((mid - skew - self.half_spread_ticks) // 1)
            ask = -int(-(mid - skew + self.half_spread_ticks) // 1)
            asset = bt.asset  # snap to the venue's (possibly band-dependent) tick grid
            bid = asset.snap(min(bid, asset.step(d.best_ask_tick, -1)), True)
            ask = asset.snap(max(ask, asset.step(d.best_bid_tick, 1)), False)
            for side, price, allowed in (
                (1, bid, bt.position + self.qty_lots <= self.max_position),
                (-1, ask, bt.position - self.qty_lots >= -self.max_position),
            ):
                oid = live.get(side)
                order = bt.orders.get(oid) if oid is not None else None
                if order is not None and order.status.active:
                    if order.price == price and allowed:
                        continue
                    if order.req.name != "CANCEL":
                        bt.cancel(oid)  # type: ignore[arg-type]
                if not allowed or price < 1:
                    continue
                live[side] = next_id
                send = bt.submit_buy_ticks if side > 0 else bt.submit_sell_ticks
                send(next_id, price, self.qty_lots, tif)
                next_id += 1
            bt.clear_inactive_orders()


@dataclass(slots=True)
class CrossVenueMaker:
    """Two-sided quoter whose fair value comes from a reference feed (``HftBacktest(refs=...)``).

    At every wake-up (a feed event of the traded book or of the reference, an order response, or
    ``timer_ns`` of silence) it computes

    * ``basis``: an exponentially weighted mean of ``log(mid / ref_mid)`` with half-life
      ``basis_halflife_ns`` on the local clock, so a slow price difference between the venues is
      absorbed while a fast move of the reference is not;
    * ``fair = ref_mid * exp(basis) * (1 - skew_bps * 1e-4 * position / max_position)``;

    and quotes ``qty_lots`` at ``fair * (1 - half_spread_bps * 1e-4)`` (rounded down) and
    ``fair * (1 + half_spread_bps * 1e-4)`` (rounded up), never crossing the traded touch.  A
    live quote is replaced once its price is ``requote_ticks`` or more away from the target;
    quoting a side stops at ``max_position`` lots.  Nothing is quoted during ``warmup_ns`` after
    the first price of both books, and both quotes are pulled while the reference mid has not
    changed for ``max_ref_age_ns`` (a gap in the reference feed must not leave quotes priced on a
    stale fair value; ``0`` turns this off).  After a run, ``requotes`` counts replaced quotes and
    ``stale_pulls`` the wake-ups spent with the quotes pulled for a stale reference.

    The edge it is built for: when the reference leads, the quote moves out of the way before
    the traded book does, so fewer of its fills are the stale quotes informed takers pick off.
    Whether that pays after fees is an empirical question (``docs/cross-venue.md``).
    """

    ref: str = "ref"
    half_spread_bps: float = 2.0
    qty_lots: int = 1
    max_position: int = 5
    skew_bps: float = 1.0
    basis_halflife_ns: int = 30_000_000_000
    warmup_ns: int = 10_000_000_000
    requote_ticks: int = 1
    max_ref_age_ns: int = 5_000_000_000
    timer_ns: int = 100_000_000
    post_only: bool = True
    stale_pulls: int = 0
    requotes: int = 0

    def __call__(self, bt: HftBacktest) -> None:
        if self.max_position < self.qty_lots or self.qty_lots < 1:
            raise ValueError("need 1 <= qty_lots <= max_position")
        tif = TimeInForce.GTX if self.post_only else TimeInForce.GTC
        asset = bt.asset
        tick = float(asset.tick_size)
        ref = bt.ref(self.ref)
        rtick = float(ref.tick_size) / 2.0  # (bid + ask) ticks * rtick = mid
        tau = self.basis_halflife_ns / math.log(2.0)
        hs = self.half_spread_bps * 1e-4
        live: dict[int, int] = {}
        next_id = 1
        basis: float | None = None
        t_basis = start = ref_t = 0
        last_ref = -1
        while not bt.done:
            bt.wait_next_feed(include_order_resp=True, timeout_ns=self.timer_ns)
            d = bt.depth
            if not (d.has_bid and d.has_ask and ref.has_bid and ref.has_ask):
                continue
            now = bt.current_timestamp
            ref_ticks = ref.best_bid_tick + ref.best_ask_tick
            ref_mid = ref_ticks * rtick
            mid = (d.best_bid_tick + d.best_ask_tick) * tick / 2.0
            x = math.log(mid / ref_mid)
            if basis is None:
                basis, t_basis, start, ref_t, last_ref = x, now, now, now, ref_ticks
            else:
                basis += (1.0 - math.exp(-(now - t_basis) / tau)) * (x - basis)
                t_basis = now
                if ref_ticks != last_ref:
                    last_ref, ref_t = ref_ticks, now
            if now - start < self.warmup_ns:
                continue
            pos = bt.position
            stale = self.max_ref_age_ns > 0 and now - ref_t > self.max_ref_age_ns
            if stale:
                self.stale_pulls += 1
            skew = 1.0 - self.skew_bps * 1e-4 * pos / self.max_position
            fair = ref_mid * math.exp(basis) * skew
            bid = math.floor(fair * (1.0 - hs) / tick)
            ask = math.ceil(fair * (1.0 + hs) / tick)
            bid = asset.snap(min(bid, asset.step(d.best_ask_tick, -1)), True)
            ask = asset.snap(max(ask, asset.step(d.best_bid_tick, 1)), False)
            for side, price, allowed in (
                (1, bid, not stale and pos + self.qty_lots <= self.max_position),
                (-1, ask, not stale and pos - self.qty_lots >= -self.max_position),
            ):
                oid = live.get(side)
                order = bt.orders.get(oid) if oid is not None else None
                if order is not None and order.status.active:
                    if allowed and abs(order.price - price) < self.requote_ticks:
                        continue
                    if order.req.name != "CANCEL":
                        bt.cancel(oid)  # type: ignore[arg-type]
                    if allowed:
                        self.requotes += 1
                if not allowed or price < 1:
                    continue
                live[side] = next_id
                send = bt.submit_buy_ticks if side > 0 else bt.submit_sell_ticks
                send(next_id, price, self.qty_lots, tif)
                next_id += 1
            bt.clear_inactive_orders()


@dataclass(slots=True)
class TouchMaker:
    """Post-only quoter that joins the touch: one order per side at the best bid and best ask.

    Every ``interval_ns`` of local time it reads the book the strategy sees and keeps one
    ``qty_lots`` GTX (post-only) order at the best bid and one at the best ask.  A side whose
    touch moved is cancelled and re-quoted under a fresh id; a side whose live order already sits
    at the touch is left alone, so its queue position is kept.  A post-only order that would
    cross on arrival (the touch moved while it was in flight) expires and is re-quoted at the
    next wake-up.  Quoting a side stops while ``position + qty_lots`` would pass ``max_position``
    lots (long) or ``position - qty_lots`` would pass ``-max_position`` (short).  The cap reads
    the position the strategy has been told, so fills still in flight can overshoot it by one
    order.

    It never reads fees or cash, so the fills of one run can be re-priced under any fee schedule
    (:func:`vietquant.hft.feestudy.fee_study`).  It uses only the strategy API, so it runs on the
    Python engine and on the native core.
    """

    qty_lots: int = 1
    max_position: int = 5
    interval_ns: int = 100_000_000

    def __post_init__(self) -> None:
        if self.qty_lots < 1 or self.max_position < self.qty_lots:
            raise ValueError("need 1 <= qty_lots <= max_position")
        if self.interval_ns < 1:
            raise ValueError("interval_ns must be positive")

    def __call__(self, bt: HftBacktest) -> None:
        live: dict[int, int] = {}  # side -> order id
        next_id = 1
        while bt.elapse(self.interval_ns):
            d = bt.depth
            if not (d.has_bid and d.has_ask):
                continue
            pos = bt.position
            for side, price, allowed in (
                (1, d.best_bid_tick, pos + self.qty_lots <= self.max_position),
                (-1, d.best_ask_tick, pos - self.qty_lots >= -self.max_position),
            ):
                oid = live.get(side)
                order = bt.orders.get(oid) if oid is not None else None
                if order is not None and order.status.active:
                    if order.price == price and allowed:
                        continue
                    if order.req != Request.CANCEL:
                        bt.cancel(oid)  # type: ignore[arg-type]
                if not allowed:
                    continue
                live[side] = next_id
                send = bt.submit_buy_ticks if side > 0 else bt.submit_sell_ticks
                send(next_id, price, self.qty_lots, TimeInForce.GTX)
                next_id += 1
            bt.clear_inactive_orders()


STRATEGIES: dict[str, Callable[..., Callable[[HftBacktest], None]]] = {
    "market_maker": MarketMaker,
    "cross_maker": CrossVenueMaker,
    "touch_maker": TouchMaker,
}


def make_strategy(spec: dict[str, Any]) -> Callable[[HftBacktest], None]:
    """Build a strategy callable from config: ``{"name": "market_maker", ...params}`` or
    ``{"callable": "package.module:function", "params": {...}}`` (called ``fn(bt, **params)``)."""
    cfg = dict(spec)
    if "callable" in cfg:
        module, _, attr = str(cfg["callable"]).partition(":")
        if not module or not attr:
            raise ValueError("callable must look like 'package.module:function'")
        fn = getattr(importlib.import_module(module), attr)
        params = dict(cfg.get("params", {}))
        return lambda bt: fn(bt, **params)
    name = str(cfg.pop("name", "market_maker"))
    if name not in STRATEGIES:
        raise ValueError(
            f"unknown strategy {name!r}; choose from {sorted(STRATEGIES)} or use 'callable'"
        )
    return STRATEGIES[name](**cfg)
