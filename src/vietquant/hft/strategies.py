"""Reference strategies for the HFT backtester (also what ``vietquant hft run`` drives)."""

from __future__ import annotations

import importlib
import math
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from vietquant.hft.asset import HftAsset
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
                if order is not None and order.status.active and order.req.name != "CANCEL":
                    if order.price == price and allowed:
                        continue
                    bt.cancel(oid)  # type: ignore[arg-type]
                if not allowed or price < 1:
                    continue
                live[side] = next_id
                send = bt.submit_buy_ticks if side > 0 else bt.submit_sell_ticks
                send(next_id, price, self.qty_lots, tif)
                next_id += 1
            bt.clear_inactive_orders()


class _Regime:
    """Regime state of :class:`CrossVenueMaker`: short-term volatility and drift of the reference
    mid, the fast-move breaker and the fill-markout guard.

    Everything is plain floats and nanoseconds so that :class:`vietquant.runtime.cross_venue.
    CrossVenueMaker` can keep the same arithmetic (``tests/test_regime_maker.py`` holds the two
    to the same quotes).  ``x`` is ``log(ref_mid)``.
    """

    __slots__ = (
        "breaker_bps",
        "breaker_ns",
        "breaker_pause_ns",
        "breaker_trips",
        "hi",
        "lo",
        "pause_until",
        "pending",
        "recent",
        "sig2",
        "t_last",
        "tox_bps",
        "tox_horizon_ns",
        "tox_n",
        "tox_pause_ns",
        "tox_trips",
        "trend",
        "trend_tau",
        "vol_tau",
        "x_last",
    )

    def __init__(
        self,
        vol_window_ns: float,
        trend_halflife_ns: float,
        breaker_bps: float,
        breaker_ns: int,
        breaker_pause_ns: int,
        tox_bps: float,
        tox_horizon_ns: int,
        tox_n: int,
        tox_pause_ns: int,
    ) -> None:
        self.vol_tau = vol_window_ns
        self.trend_tau = trend_halflife_ns / math.log(2.0)
        self.breaker_bps, self.breaker_ns, self.breaker_pause_ns = (
            breaker_bps,
            breaker_ns,
            breaker_pause_ns,
        )
        self.tox_bps, self.tox_horizon_ns, self.tox_n = tox_bps, tox_horizon_ns, tox_n
        self.tox_pause_ns = tox_pause_ns
        self.sig2 = 0.0
        self.trend = self.x_last = 0.0
        self.t_last = -1
        self.pause_until = 0
        self.breaker_trips = self.tox_trips = 0
        self.hi: deque[tuple[int, float]] = deque()
        self.lo: deque[tuple[int, float]] = deque()
        self.pending: deque[tuple[int, int, float]] = deque()
        self.recent: deque[float] = deque(maxlen=max(1, tox_n))

    def observe(self, now: int, x: float) -> None:
        """Fold in the reference ``log(mid)`` seen at ``now``."""
        if self.t_last < 0:
            self.trend = self.x_last = x
            self.t_last = now
            return
        dt = now - self.t_last
        moved = x != self.x_last
        if self.vol_tau > 0 and (moved or self.sig2 > 0.0):
            self.sig2 *= math.exp(-dt / self.vol_tau)
            if moved:
                r = (x - self.x_last) * 1e4
                self.sig2 += r * r
        if self.trend_tau > 0 and dt > 0:
            self.trend += (1.0 - math.exp(-dt / self.trend_tau)) * (x - self.trend)
        if self.breaker_bps > 0:
            hi, lo = self.hi, self.lo
            while hi and hi[-1][1] <= x:
                hi.pop()
            hi.append((now, x))
            while lo and lo[-1][1] >= x:
                lo.pop()
            lo.append((now, x))
            cut = now - self.breaker_ns
            while hi and hi[0][0] < cut:
                hi.popleft()
            while lo and lo[0][0] < cut:
                lo.popleft()
            if hi and (hi[0][1] - lo[0][1]) * 1e4 > self.breaker_bps:
                if now >= self.pause_until:
                    self.breaker_trips += 1
                self.pause_until = max(self.pause_until, now + self.breaker_pause_ns)
        self.x_last, self.t_last = x, now

    @property
    def sigma_bps(self) -> float:
        return math.sqrt(self.sig2)

    def drift_bps(self, x: float) -> float:
        return (x - self.trend) * 1e4

    def fill(self, now: int, side: int, price: float) -> None:
        """Register an own fill the strategy learned of at ``now``."""
        self.pending.append((now, side, price))

    def mature(self, now: int, fair: float) -> None:
        """Score fills older than the horizon against ``fair`` and pause on adverse markouts."""
        pending = self.pending
        scored = False
        while pending and now - pending[0][0] >= self.tox_horizon_ns:
            _, side, price = pending.popleft()
            self.recent.append(side * (fair / price - 1.0) * 1e4)
            scored = True
        if scored and len(self.recent) >= self.tox_n:
            if sum(self.recent) / len(self.recent) < -self.tox_bps:
                if now >= self.pause_until:
                    self.tox_trips += 1
                self.pause_until = max(self.pause_until, now + self.tox_pause_ns)
                self.recent.clear()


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

    Regime controls (all off by default, which is the behaviour above; ``docs/cross-venue.md``
    explains each and how it was chosen):

    * ``vol_k`` > 0: the half spread is ``max(half_spread_bps, vol_k * sigma)`` where ``sigma``
      (bps) is the root of the exponentially weighted sum of squared reference-mid moves with time
      constant ``vol_window_ns``, i.e. the realised volatility of the last few seconds;
    * ``trend_pull_bps`` > 0: with ``drift`` the reference ``log(mid)`` minus its exponential
      average (half-life ``trend_halflife_ns``) in bps, the ask is pulled while ``drift >
      trend_pull_bps`` and the bid while ``drift < -trend_pull_bps``, the side a continuing move
      would run over;
    * ``breaker_bps`` > 0: when the reference mid's range (high to low, sampled at every wake-up)
      over the last ``breaker_window_ns`` exceeds ``breaker_bps``, both quotes are pulled until
      ``breaker_pause_ns`` after the last wake-up that saw it;
    * ``tox_bps`` > 0: each own fill is scored ``tox_horizon_ns`` later against the fair value
      (signed bps, negative when the fair value moved against the fill); when the mean of the last
      ``tox_fills`` scores is below ``-tox_bps`` both quotes are pulled for ``tox_pause_ns``;
    * ``count_resting``: a quote is sent only if the position plus every working order of that
      side, including a replaced one whose cancel is still in flight, plus the new quote stays
      within ``max_position``, so the position cannot pass the limit;
    * ``stale_on_silence``: the reference counts as stale when none of its best prices or sizes
      changed for ``max_ref_age_ns`` (feed silence), not when the mid alone stood still (needs a
      reference tape that keeps quotes whose prices did not change);
    * ``max_feed_lag_ns`` > 0 (default 2 s, the runtime maker's 2.0 s): both quotes are pulled at
      a wake-up while the latest depth event of the traded book or of the reference that the
      maker has been given is older than that, ``local clock - exch_ts``: a feed that arrives
      late, queues up behind a busy event loop or has gone silent leaves old news in the book,
      counted in ``lag_pulls``.

    ``breaker_trips``, ``tox_trips``, ``paused`` (wake-ups spent paused) and ``trend_pulls``
    (wake-ups with a side pulled by the drift rule) count what the controls did.

    Market-making kit, all off by default (``docs/hft-kit.md``; the maths lives in
    :class:`vietquant.optimal.mm_kit.MakerKit`, shared with the event runtime's maker, so the two
    engines make the same decisions):

    * ``quote_model``: a name or ``{"name", "params"}`` of the ``quote_models`` slot; the model's
      per-side depths replace ``half_spread_bps``, ``skew_bps`` and ``vol_k``;
    * ``alpha``: ``{"signals", "horizon_s", "forgetting", "ridge", "cap_bps", "warmup_s", ...}``,
      an online ridge model on causal signals of the traded touch, its trades and the reference;
      its prediction (bps) multiplies the fair value;
    * ``as_premium``: ``{"horizon_s", "prior_bps", "half_life_fills", "buckets"}``, the measured
      adverse selection of each side, added to that side's half spread;
    * ``intensity``: rolling refit of the fill intensity ``A, k`` from the maker's own exposure;
    * ``cancel_on_lead_bps`` > 0 with ``lead_window_ms``: pull the side a stale quote would be hit
      on when the reference mid moves that far against the traded mid over the window;
    * ``pending_fence``: no new quote on a side while an order of that side is unreconciled.

    ``lead_pulls``, ``fence_blocks`` and ``alpha_zeroed`` (alpha set to zero by the flicker guard)
    count what they did.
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
    vol_k: float = 0.0
    vol_window_ns: int = 5_000_000_000
    trend_pull_bps: float = 0.0
    trend_halflife_ns: int = 10_000_000_000
    breaker_bps: float = 0.0
    breaker_window_ns: int = 1_000_000_000
    breaker_pause_ns: int = 5_000_000_000
    tox_bps: float = 0.0
    tox_horizon_ns: int = 2_000_000_000
    tox_fills: int = 4
    tox_pause_ns: int = 30_000_000_000
    count_resting: bool = False
    stale_on_silence: bool = False
    max_feed_lag_ns: int = 2_000_000_000
    stale_pulls: int = 0
    requotes: int = 0
    breaker_trips: int = 0
    tox_trips: int = 0
    paused: int = 0
    trend_pulls: int = 0
    quote_model: Any = None
    alpha: Any = None
    as_premium: Any = None
    intensity: Any = None
    cancel_on_lead_bps: float = 0.0
    lead_window_ms: float = 50.0
    pending_fence: bool = False
    lead_pulls: int = 0
    fence_blocks: int = 0
    alpha_zeroed: int = 0
    lag_pulls: int = 0

    def __call__(self, bt: HftBacktest) -> None:
        if self.max_position < self.qty_lots or self.qty_lots < 1:
            raise ValueError("need 1 <= qty_lots <= max_position")
        if min(self.vol_k, self.trend_pull_bps, self.breaker_bps, self.tox_bps) < 0:
            raise ValueError("vol_k, trend_pull_bps, breaker_bps and tox_bps must be >= 0")
        if self.tox_fills < 1:
            raise ValueError("tox_fills must be at least 1")
        if self.max_feed_lag_ns < 0:
            raise ValueError("max_feed_lag_ns must be >= 0")
        kit = None
        feed = None
        if (
            self.quote_model is not None
            or self.alpha
            or self.as_premium
            or self.intensity
            or self.cancel_on_lead_bps
            or self.pending_fence
        ):
            from vietquant.optimal.mm_kit import MakerKit

            kit = MakerKit(
                quote_model=self.quote_model,
                alpha=self.alpha,
                as_premium=self.as_premium,
                intensity=self.intensity,
                cancel_on_lead_bps=self.cancel_on_lead_bps,
                lead_window_ms=self.lead_window_ms,
                pending_fence=self.pending_fence,
                engine_defaults={
                    "half_spread_bps": self.half_spread_bps,
                    "skew_bps": self.skew_bps,
                    "vol_k": self.vol_k,
                },
            )
            if kit.alpha is not None:
                from vietquant.hft.kit import SignalFeed

                feed = SignalFeed(
                    kit.feed_signals, sample_ms=kit.sample_ms, window_ms=kit.window_ms
                )
        tif = TimeInForce.GTX if self.post_only else TimeInForce.GTC
        asset = bt.asset
        tick = float(asset.tick_size)
        ref = bt.ref(self.ref)
        rtick = float(ref.tick_size) / 2.0  # (bid + ask) ticks * rtick = mid
        tau = self.basis_halflife_ns / math.log(2.0)
        hs = self.half_spread_bps * 1e-4
        needs_sigma = kit is not None and kit.needs_sigma
        regime = (
            _Regime(
                self.vol_window_ns if self.vol_k > 0 or needs_sigma else 0,
                self.trend_halflife_ns if self.trend_pull_bps > 0 else 0,
                self.breaker_bps,
                self.breaker_window_ns,
                self.breaker_pause_ns,
                self.tox_bps,
                self.tox_horizon_ns,
                self.tox_fills,
                self.tox_pause_ns,
            )
            if self.vol_k > 0
            or self.trend_pull_bps > 0
            or self.breaker_bps > 0
            or self.tox_bps > 0
            or needs_sigma
            else None
        )
        watch_fills = self.tox_bps > 0 or (
            kit is not None and (kit.book is not None or kit.intensity is not None)
        )
        fee_bps = float(bt.fees.maker_bps)
        seen: dict[int, tuple[int, int]] = {}  # order id -> (exec_qty, traded_value) scored
        live: dict[int, int] = {}
        next_id = 1
        basis: float | None = None
        t_basis = start = ref_t = 0
        last_ref: tuple[int, ...] | int = -1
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
            alive: tuple[int, ...] | int = (
                (ref.best_bid_tick, ref.best_ask_tick, ref.bids[ref.best_bid_tick],
                 ref.asks[ref.best_ask_tick])
                if self.stale_on_silence
                else ref_ticks
            )  # fmt: skip
            if basis is None:
                basis, t_basis, start, ref_t, last_ref = x, now, now, now, alive
            else:
                basis += (1.0 - math.exp(-(now - t_basis) / tau)) * (x - basis)
                t_basis = now
                if alive != last_ref:
                    last_ref, ref_t = alive, now
            bid_q, ask_q = d.bids[d.best_bid_tick], d.asks[d.best_ask_tick]
            imbalance = (bid_q - ask_q) / (bid_q + ask_q)
            if regime is not None:
                regime.observe(now, math.log(ref_mid))
            if watch_fills:
                for oid, o in bt.orders.items():
                    done_qty, done_val = seen.get(oid, (0, 0))
                    if o.exec_qty > done_qty:
                        px = (o.traded_value - done_val) / (o.exec_qty - done_qty) * tick
                        if self.tox_bps > 0 and regime is not None:
                            regime.fill(now, o.side, px)
                        if kit is not None:
                            kit.on_fill(now, o.side, mid, imbalance)
                        seen[oid] = (o.exec_qty, o.traded_value)
            if kit is not None:
                values = None
                if feed is not None:
                    values = feed.advance(now)
                    feed.touch(now, d.best_bid_tick, bid_q, d.best_ask_tick, ask_q)
                    feed.ref(now, ref.best_bid_tick, ref.best_ask_tick)
                    for _, trade_side, _, trade_qty in bt.last_trades:
                        feed.trade(now, trade_side, trade_qty)
                    bt.clear_last_trades()
                kit.observe(now, mid, ref_mid, ref_mid * math.exp(basis), values)
            if now - start < self.warmup_ns:
                continue
            pos = bt.position
            stale = self.max_ref_age_ns > 0 and now - ref_t > self.max_ref_age_ns
            if stale:
                self.stale_pulls += 1
            if self.max_feed_lag_ns > 0:
                seen_x, seen_r = bt.feed_ts_ns, bt.ref_feed_ts_ns(self.ref)
                if (seen_x is not None and now - seen_x > self.max_feed_lag_ns) or (
                    seen_r is not None and now - seen_r > self.max_feed_lag_ns
                ):
                    self.lag_pulls += 1
                    stale = True
            hs_now, pull_bid, pull_ask = hs, False, False
            if regime is not None:
                if self.vol_k > 0:
                    hs_now = max(hs, self.vol_k * regime.sigma_bps * 1e-4)
                if self.trend_pull_bps > 0:
                    drift = regime.drift_bps(math.log(ref_mid))
                    pull_ask, pull_bid = drift > self.trend_pull_bps, drift < -self.trend_pull_bps
                    if pull_ask or pull_bid:
                        self.trend_pulls += 1
                if self.tox_bps > 0:
                    regime.mature(now, ref_mid * math.exp(basis))
                if now < regime.pause_until:
                    stale = True
                    self.paused += 1
            if kit is not None:
                pull_bid, pull_ask = pull_bid or kit.pull_bid, pull_ask or kit.pull_ask
            fair_f = ref_mid * math.exp(basis)
            if kit is not None and kit.alpha_bps != 0.0:
                fair_f *= 1.0 + kit.alpha_bps * 1e-4
            bid: int | None
            ask: int | None
            if kit is not None and kit.model is not None:
                assert regime is not None
                depths = kit.depths(
                    fair=fair_f,
                    sigma_bps=regime.sigma_bps / math.sqrt(regime.vol_tau / 1e9),
                    vol_bps=regime.sigma_bps,
                    inventory=float(pos),
                    max_inventory=float(self.max_position),
                    size=float(self.qty_lots),
                    tick=tick,
                    fee_bps=fee_bps,
                    imbalance=imbalance,
                )
                bid = (
                    None
                    if depths.bid is None
                    else math.floor(fair_f * (1.0 - depths.bid * 1e-4) / tick)
                )
                ask = (
                    None
                    if depths.ask is None
                    else math.ceil(fair_f * (1.0 + depths.ask * 1e-4) / tick)
                )
            else:
                skew = 1.0 - self.skew_bps * 1e-4 * pos / self.max_position
                fair = fair_f * skew
                bid = math.floor(fair * (1.0 - hs_now) / tick)
                ask = math.ceil(fair * (1.0 + hs_now) / tick)
            if bid is not None:
                bid = asset.snap(min(bid, asset.step(d.best_ask_tick, -1)), True)
            if ask is not None:
                ask = asset.snap(max(ask, asset.step(d.best_bid_tick, 1)), False)
            for side, price, allowed in (
                (
                    1,
                    bid,
                    bid is not None
                    and not stale
                    and not pull_bid
                    and pos + self.qty_lots <= self.max_position,
                ),
                (
                    -1,
                    ask,
                    ask is not None
                    and not stale
                    and not pull_ask
                    and pos - self.qty_lots >= -self.max_position,
                ),
            ):
                oid = live.get(side)
                order = bt.orders.get(oid) if oid is not None else None
                if order is not None and order.status.active and order.req.name != "CANCEL":
                    # (an order whose cancel is in flight is as good as gone: it is not kept)
                    if allowed and abs(order.price - price) < self.requote_ticks:  # type: ignore[operator]
                        continue
                    bt.cancel(oid)  # type: ignore[arg-type]
                    if allowed:
                        self.requotes += 1
                if not allowed or price is None or price < 1:
                    continue
                if kit is not None and kit.fence.enabled:
                    working_orders = sum(
                        1 for o in bt.orders.values() if o.side == side and o.status.active
                    )
                    if kit.fence.blocked(working_orders):
                        continue
                if self.count_resting:
                    working = sum(
                        o.leaves for o in bt.orders.values() if o.side == side and o.status.active
                    )
                    if abs(pos + side * (working + self.qty_lots)) > self.max_position:
                        continue
                live[side] = next_id
                send = bt.submit_buy_ticks if side > 0 else bt.submit_sell_ticks
                send(next_id, price, self.qty_lots, tif)
                next_id += 1
            if regime is not None:
                self.breaker_trips, self.tox_trips = regime.breaker_trips, regime.tox_trips
            if kit is not None:
                self.lead_pulls, self.fence_blocks = kit.lead_pulls, kit.fence.blocks
                self.alpha_zeroed = kit.alpha_zeroed
                if kit.intensity is not None:
                    kit.exposure(
                        now,
                        self._depth_bps(bt, live.get(1), mid, tick, 1),
                        self._depth_bps(bt, live.get(-1), mid, tick, -1),
                    )
            bt.clear_inactive_orders()
            if watch_fills and len(seen) > 64:
                seen = {k: v for k, v in seen.items() if k in bt.orders}

    @staticmethod
    def _depth_bps(
        bt: HftBacktest, oid: int | None, mid: float, tick: float, side: int
    ) -> float | None:
        """Depth in bps from the traded mid of the live (not cancelling) order ``oid``."""
        order = bt.orders.get(oid) if oid is not None else None
        if order is None or not order.status.active or order.req.name == "CANCEL":
            return None
        price = order.price * tick
        return (mid - price) / mid * 1e4 if side > 0 else (price - mid) / mid * 1e4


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
                if order is not None and order.status.active and order.req != Request.CANCEL:
                    if order.price == price and allowed:
                        continue
                    bt.cancel(oid)  # type: ignore[arg-type]
                if not allowed:
                    continue
                live[side] = next_id
                send = bt.submit_buy_ticks if side > 0 else bt.submit_sell_ticks
                send(next_id, price, self.qty_lots, TimeInForce.GTX)
                next_id += 1
            bt.clear_inactive_orders()


#: ``vietquant.runtime.cross_venue.CrossVenueMaker`` parameters that only exist in the runtime
#: (identity, wiring, reporting and the retry after a rejection); the tick simulator has no use
#: for them.
_RUNTIME_ONLY = frozenset({"strategy_id", "instrument", "instruments", "reference", "report_s",
                           "retry_s"})  # fmt: skip
#: parameters with the same name and unit in both engines
_SAME = frozenset({
    "requote_ticks", "vol_k", "trend_pull_bps", "breaker_bps", "tox_bps", "tox_fills",
    "count_resting", "stale_on_silence", "quote_model", "alpha", "as_premium", "intensity",
    "cancel_on_lead_bps", "lead_window_ms", "pending_fence",
})  # fmt: skip
#: seconds in the runtime, nanoseconds here
_SECONDS = frozenset({
    "basis_halflife_s", "warmup_s", "max_ref_age_s", "vol_window_s", "trend_halflife_s",
    "breaker_window_s", "breaker_pause_s", "tox_horizon_s", "tox_pause_s", "max_feed_lag_s",
})  # fmt: skip


def cross_maker_params(
    params: Mapping[str, Any], asset: HftAsset, *, ref: str = "ref"
) -> dict[str, Any]:
    """Keyword arguments of :class:`CrossVenueMaker` for the parameters of the runtime
    :class:`vietquant.runtime.cross_venue.CrossVenueMaker` (a node config's ``params``).

    The runtime counts in seconds and ``Decimal`` sizes of the instrument, the tick simulator in
    nanoseconds and lots of ``asset``: ``*_s`` and ``timer_ms`` become ``*_ns``, ``quote_size``
    and ``max_position`` become ``qty_lots`` and ``max_position`` in lots (they must be whole
    lots), ``skew_bps`` defaults to ``half_spread_bps`` as in the runtime.  Everything the runtime
    maker reads and the tick maker has too (regime and kit controls, ``count_resting``,
    ``stale_on_silence``, ``max_feed_lag_s``) is passed on; what is not set keeps the shared
    default.  Wiring-only parameters (``instrument``, ``reference``, ``report_s``, ``retry_s``,
    ...) are dropped, and an unknown name raises, so a new runtime parameter cannot silently stay
    out of a tick-simulator run."""
    out: dict[str, Any] = {"ref": ref}
    for name, value in params.items():
        if name in _RUNTIME_ONLY:
            continue
        if name in _SAME:
            out[name] = value
        elif name in _SECONDS:
            out[name[:-2] + "_ns"] = round(float(value) * 1e9)
        elif name == "timer_ms":
            out["timer_ns"] = round(float(value) * 1e6)
        elif name in ("half_spread_bps", "skew_bps"):
            out[name] = float(value)
        elif name in ("quote_size", "max_position"):
            out["qty_lots" if name == "quote_size" else name] = asset.to_lots(Decimal(str(value)))
        else:
            raise ValueError(f"unknown cross_venue_maker parameter {name!r}")
    out.setdefault("skew_bps", out.get("half_spread_bps", 2.0))  # 2: the shared default spread
    return out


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
