"""Guards of a quoting engine, as sans-IO objects both the tick simulator's maker and the event
runtime's maker call, so they cannot drift apart.

* :class:`LeadGuard` - cancel-on-lead.  When the reference venue's mid has moved against the
  traded venue's mid by more than a threshold over a short window, a resting quote on the side
  that move would run over is stale; pull that side.
* :class:`FlickerGuard` - the book-imbalance spoof guard.  Resting-order imbalance predicts
  price, and spoofers reverse engineer that input.  The guard trips (the alpha term is set to
  zero) when the signed queue imbalance of the traded touch flips sign too often in a window
  (flicker), or when the book and the trade flow disagree (a bid-heavy book while sells hit
  it, an ask-heavy book while buys lift it).
* :class:`PendingFence` - no new quote on a side while an order of that side is unreconciled.
"""

from __future__ import annotations

import math
from collections import deque

__all__ = ["FlickerGuard", "LeadGuard", "PendingFence"]

_NS = 1_000_000_000


class LeadGuard:
    """Which sides to pull because the reference moved against the traded mid.

    ``lead = 1e4 * [(ln R_t - ln R_{t-w}) - (ln M_t - ln M_{t-w})]`` in bps, with ``R`` the
    reference mid, ``M`` the traded mid, ``w = window_ns`` and the ``t - w`` value the last
    observation at or before ``t - w``.  ``lead > threshold_bps`` (the reference went up first)
    pulls the ask: a resting ask would be hit when the traded price catches up.  ``lead <
    -threshold_bps`` pulls the bid.  Nothing is pulled until the history reaches back ``w``.
    """

    __slots__ = ("_hist", "lead_bps", "threshold_bps", "trips", "window_ns")

    def __init__(self, threshold_bps: float, window_ns: int) -> None:
        if not (isinstance(threshold_bps, int | float) and math.isfinite(threshold_bps)):
            raise ValueError("threshold_bps must be a finite number")
        if threshold_bps <= 0:
            raise ValueError("threshold_bps must be positive")
        if isinstance(window_ns, bool) or not isinstance(window_ns, int) or window_ns < 1:
            raise ValueError("window_ns must be a positive integer")
        self.threshold_bps = float(threshold_bps)
        self.window_ns = window_ns
        self._hist: deque[tuple[int, float, float]] = deque()
        self.lead_bps = 0.0
        self.trips = 0

    def update(self, now: int, ref_mid: float, traded_mid: float) -> tuple[bool, bool]:
        """Fold in the mids seen at ``now``; returns ``(pull_bid, pull_ask)``."""
        hist = self._hist
        hist.append((now, math.log(ref_mid), math.log(traded_mid)))
        cut = now - self.window_ns
        while len(hist) > 1 and hist[1][0] <= cut:
            hist.popleft()
        t0, r0, m0 = hist[0]
        if t0 > cut:
            self.lead_bps = 0.0
            return False, False
        _, r1, m1 = hist[-1]
        lead = ((r1 - r0) - (m1 - m0)) * 1e4
        self.lead_bps = lead
        pull_ask, pull_bid = lead > self.threshold_bps, lead < -self.threshold_bps
        if pull_ask or pull_bid:
            self.trips += 1
        return pull_bid, pull_ask


class FlickerGuard:
    """Trip when the queue imbalance flickers or disagrees with the trade flow.

    ``update(now, queue_imbalance, trade_imbalance)`` takes both in ``[-1, 1]`` (the book's
    ``(Qb - Qa) / (Qb + Qa)`` at the touch and the signed trade volume over the signal window
    scaled to ``[-1, 1]``).  The imbalance has a state ``+1`` above ``imbalance`` and ``-1``
    below ``-imbalance`` (it keeps the last one in between); ``flips`` state changes within
    ``window_s`` trip the guard as flicker.  A disagreement is ``queue_imbalance * trade_imbalance
    < 0`` with ``|queue_imbalance| >= imbalance`` and ``|trade_imbalance| >= trade``.  Once
    tripped it stays tripped ``hold_s`` seconds.  :meth:`update` returns whether the alpha term
    should be zero now.
    """

    __slots__ = (
        "_flips",
        "_hold_until",
        "_state",
        "flicker_trips",
        "flips",
        "hold_ns",
        "imbalance",
        "split_trips",
        "trade",
        "window_ns",
    )

    def __init__(
        self,
        *,
        window_s: float = 2.0,
        flips: int = 4,
        imbalance: float = 0.5,
        trade: float = 0.3,
        hold_s: float = 2.0,
    ) -> None:
        for name, value in (("window_s", window_s), ("imbalance", imbalance), ("trade", trade)):
            if not (isinstance(value, int | float) and math.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be a positive number")
        if imbalance >= 1 or trade > 1:
            raise ValueError("imbalance must be below 1 and trade at most 1")
        if isinstance(flips, bool) or not isinstance(flips, int) or flips < 2:
            raise ValueError("flips must be an integer >= 2")
        if not (isinstance(hold_s, int | float) and math.isfinite(hold_s) and hold_s >= 0):
            raise ValueError("hold_s must be a finite number >= 0")
        self.window_ns = int(window_s * _NS)
        self.flips = flips
        self.imbalance = float(imbalance)
        self.trade = float(trade)
        self.hold_ns = int(hold_s * _NS)
        self._state = 0
        self._flips: deque[int] = deque()
        self._hold_until = 0
        self.flicker_trips = 0
        self.split_trips = 0

    def update(self, now: int, queue_imbalance: float, trade_imbalance: float) -> bool:
        if queue_imbalance != queue_imbalance:
            return now < self._hold_until
        state = self._state
        if queue_imbalance >= self.imbalance:
            new = 1
        elif queue_imbalance <= -self.imbalance:
            new = -1
        else:
            new = state
        flips = self._flips
        if new != state:
            if state != 0:
                flips.append(now)
            self._state = new
        cut = now - self.window_ns
        while flips and flips[0] < cut:
            flips.popleft()
        tripped = False
        if len(flips) >= self.flips:
            self.flicker_trips += 1
            flips.clear()
            tripped = True
        if (
            trade_imbalance == trade_imbalance
            and abs(queue_imbalance) >= self.imbalance
            and abs(trade_imbalance) >= self.trade
            and queue_imbalance * trade_imbalance < 0
        ):
            self.split_trips += 1
            tripped = True
        if tripped:
            self._hold_until = max(self._hold_until, now + self.hold_ns)
        return tripped or now < self._hold_until


class PendingFence:
    """No new quote on a side while an order of that side is still unreconciled.

    The engine tells the fence how many orders of the side are still working after it has sent
    its cancel (``blocked(working)``): a cancel in flight may still fill, and a replacement sent
    now would double the exposure.  ``enabled`` False never blocks.  ``blocks`` counts the
    wake-ups where a quote was held back.
    """

    __slots__ = ("blocks", "enabled")

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = bool(enabled)
        self.blocks = 0

    def blocked(self, working: int) -> bool:
        if self.enabled and working > 0:
            self.blocks += 1
            return True
        return False
