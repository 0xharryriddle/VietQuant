"""Accelerated parameter screening: strict-crossing fills precomputed per time window.

This follows hftbacktest's "Accelerated Backtesting" tutorial: for every window ``[t, t +
interval)`` the tape is reduced once to two thresholds, after which any quote placed at the
window start is answered by a comparison.

* a **bid** at price ``p`` fills iff ``p >= bid_fill``, where ``bid_fill = min(lowest best ask,
  lowest sell-trade price + 1 tick)`` over the window (strictly through, or the book crossed);
* an **ask** at ``p`` fills iff ``p <= ask_fill``, ``ask_fill = max(highest best bid, highest
  buy-trade price - 1 tick)``.

Exchange events count in ``(t + entry, t + entry + interval]`` (the order is live after the entry
latency; the exchange book at arrival counts, because a marketable quote fills at once).  There is
no queue position (equivalent to :class:`~vietquant.hft.queue.StrictCrossQueue`), no partial fills
and no response latency: use it to screen thousands of parameter sets, then confirm the survivors
with :class:`~vietquant.hft.engine.HftBacktest`.  Needs NumPy (``vietquant[fast]``).  The tape
reduction is one pass in pure Python; the parameter sweep is vectorised over the grid.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from vietquant.hft import events as ev
from vietquant.hft.asset import HftAsset
from vietquant.hft.depth import NO_ASK, NO_BID, Depth
from vietquant.hft.events import Event

NO_BID_FILL = 1 << 62  # no bid can fill
NO_ASK_FILL = -1  # no ask can fill


def _numpy() -> Any:
    try:
        import numpy as np
    except ModuleNotFoundError as exc:
        if exc.name != "numpy":
            raise
        from vietquant.distribution import extra_install_command

        raise ModuleNotFoundError(
            f"vietquant.hft.accel needs numpy; {extra_install_command('fast')}", name="numpy"
        ) from None
    return np


@dataclass(frozen=True, slots=True)
class FillGrid:
    """Per-window arrays (int64, ticks): ``ts`` window start, ``bid0``/``ask0`` best prices as the
    strategy sees them at the window start (``0`` / ``NO_ASK`` when empty), ``bid_fill`` and
    ``ask_fill`` thresholds (``NO_BID_FILL`` / ``NO_ASK_FILL`` when nothing can fill)."""

    ts: Any
    bid0: Any
    ask0: Any
    bid_fill: Any
    ask_fill: Any
    interval_ns: int
    entry_latency_ns: int


def precompute_fills(
    events: Sequence[Event],
    asset: HftAsset,
    *,
    interval_ns: int,
    entry_latency_ns: int = 0,
) -> FillGrid:
    """Reduce a tape to a :class:`FillGrid`; windows start on multiples of ``interval_ns``."""
    np = _numpy()
    if interval_ns < 1 or entry_latency_ns < 0:
        raise ValueError("interval_ns must be positive and entry_latency_ns non-negative")
    ex, ex_ts, lc, lc_ts, _, _ = ev.split_timelines(list(events))
    if not ex_ts:
        raise ValueError("the tape has no exchange events")
    first = min(ex_ts[0], lc_ts[0] if lc_ts else ex_ts[0])
    last = max(ex_ts[-1], lc_ts[-1] if lc_ts else ex_ts[-1])
    start = first - first % interval_ns
    n = (last - start) // interval_ns + 1

    # local best prices at each window start
    bid0 = [NO_BID] * n
    ask0 = [NO_ASK] * n
    ld = Depth(asset.tick_size, asset.lot_size)
    j = 0
    for i in range(n):
        t = start + i * interval_ns
        while j < len(lc) and lc_ts[j] <= t:
            _apply(ld, lc[j])
            j += 1
        bid0[i], ask0[i] = ld.best_bid, ld.best_ask

    # exchange extremes per window (order live in (t + L, t + L + interval])
    bid_fill = [NO_BID_FILL] * n
    ask_fill = [NO_ASK_FILL] * n
    xd = Depth(asset.tick_size, asset.lot_size)
    k = 0
    for i in range(n):
        lo = start + i * interval_ns + entry_latency_ns
        hi = lo + interval_ns
        while k < len(ex) and ex_ts[k] <= lo:
            _apply(xd, ex[k])
            k += 1
        ask_min = xd.best_ask if xd.asks else NO_BID_FILL
        bid_max = xd.best_bid if xd.bids else NO_ASK_FILL
        sell_low = NO_BID_FILL
        buy_high = NO_ASK_FILL
        m = k
        while m < len(ex) and ex_ts[m] <= hi:
            e = ex[m]
            if e.kind == ev.TRADE:
                if e.side > 0:
                    buy_high = max(buy_high, e.price - 1)
                else:
                    sell_low = min(sell_low, e.price + 1)
            else:
                _apply(xd, e)
                if xd.asks:
                    ask_min = min(ask_min, xd.best_ask)
                if xd.bids:
                    bid_max = max(bid_max, xd.best_bid)
            m += 1
        # state must continue from the window end for the next window; replay events once
        bid_fill[i] = min(ask_min, sell_low)
        ask_fill[i] = max(bid_max, buy_high)
        # advance the exchange book to ``hi`` (events (lo, hi] were applied above except trades)
        k = m
    return FillGrid(
        np.asarray([start + i * interval_ns for i in range(n)], dtype=np.int64),
        np.asarray(bid0, dtype=np.int64),
        np.asarray(ask0, dtype=np.int64),
        np.asarray(bid_fill, dtype=np.int64),
        np.asarray(ask_fill, dtype=np.int64),
        interval_ns,
        entry_latency_ns,
    )


def _apply(d: Depth, e: Event) -> None:
    kind = e.kind
    if kind == ev.DEPTH or kind == ev.SNAPSHOT:
        d.set_level(e.side, e.price, e.qty)
    elif kind == ev.CLEAR:
        d.clear(e.side)
    elif kind in (ev.ADD, ev.CANCEL, ev.MODIFY, ev.FILL):
        raise ValueError("accelerated fills need market-by-price (L2) data")


@dataclass(frozen=True, slots=True)
class SweepResult:
    """One row per half-spread: ``pnl_ticks`` (cash in tick*lots, marked to the local mid at the
    end), ``fills``, ``final_position`` and ``sharpe`` of per-window equity increments
    (annualised with ``periods_per_year`` if given, else per-window)."""

    half_spreads: Any
    pnl_ticks: Any
    fills: Any
    final_position: Any
    sharpe: Any


def sweep_market_maker(
    grid: FillGrid,
    half_spreads: Sequence[int],
    *,
    qty_lots: int = 1,
    max_position: int = 5,
    periods_per_year: float | None = None,
) -> SweepResult:
    """Symmetric market maker quoting ``bid0 - h`` / ``ask0 + h`` (ticks, ``h >= 0``) every window.

    Vectorised over ``half_spreads``.  A side is quoted only while it would not breach
    ``max_position``.  Fills are at the quote price as a maker; equity is marked to the local
    mid at the next window start.  PnL is in ``tick * lot`` units (multiply by tick and lot size
    for currency); no fees.
    """
    np = _numpy()
    h = np.asarray(half_spreads, dtype=np.int64)
    if (h < 0).any():
        raise ValueError("half_spreads must not be negative")
    p = h.size
    pos = np.zeros(p, dtype=np.int64)
    cash = np.zeros(p, dtype=np.int64)
    nfills = np.zeros(p, dtype=np.int64)
    n = grid.ts.size
    pos_hist = np.zeros((n, p), dtype=np.int64)
    cash_hist = np.zeros((n, p), dtype=np.int64)
    mids = np.zeros(n + 1, dtype=np.float64)
    mid_prev = 0.0
    for i in range(n):
        b0, a0 = int(grid.bid0[i]), int(grid.ask0[i])
        valid = b0 > 0 and a0 < NO_ASK
        mids[i] = (b0 + a0) / 2.0 if valid else mid_prev
        mid_prev = mids[i]
        if valid:
            bid_px = b0 - h
            ask_px = a0 + h
            buy = ((pos + qty_lots <= max_position) & (bid_px >= grid.bid_fill[i])).astype(np.int64)
            sell = ((pos - qty_lots >= -max_position) & (ask_px <= grid.ask_fill[i])).astype(
                np.int64
            )
            pos += (buy - sell) * qty_lots
            cash += (sell * ask_px - buy * bid_px) * qty_lots
            nfills += buy + sell
        pos_hist[i] = pos
        cash_hist[i] = cash
    mids[n] = mid_prev
    equity = cash_hist + pos_hist * mids[1:, None]  # marked at the next window's start
    inc = np.diff(equity, axis=0) if n > 1 else np.zeros((0, p))
    with np.errstate(divide="ignore", invalid="ignore"):
        if inc.shape[0] > 1:
            sd = inc.std(axis=0, ddof=1)
            sharpe = np.where(sd > 0, inc.mean(axis=0) / sd, np.nan)
        else:
            sharpe = np.full(p, np.nan)
    if periods_per_year is not None:
        sharpe = sharpe * np.sqrt(periods_per_year)
    pnl = equity[-1] if n else np.zeros(p)
    return SweepResult(h, pnl, nfills, pos, sharpe)
