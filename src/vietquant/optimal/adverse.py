"""Measured adverse selection of a maker's own fills, as a spread premium.

Glosten and Milgrom (1985): the part of the spread that pays for trading against better
informed flow equals the expected drift of the price after a fill, conditional on being filled.
:class:`AdverseSelectionBook` measures it.  Each fill is remembered with the traded mid at the
time it was learned; ``horizon_ns`` later its *drift* is scored::

    drift = side * (mid_{t+h} / mid_t - 1) * 1e4        bps; negative = the market moved
                                                        against the fill (``side``: +1 a buy)

and folded into an exponentially weighted mean per ``(side, state bucket)``.  The state is a
scalar in ``[-1, 1]`` (the maker passes the traded touch's queue imbalance), cut into
``buckets`` equal bins.  Few fills fall in each bin, so a bin's mean is **shrunk** toward the
side's pooled mean, which is itself shrunk toward the prior, with ``prior_fills``
pseudo-observations at each step::

    pooled_hat = (n_pool * pooled + prior_fills * (-prior_bps)) / (n_pool + prior_fills)
    bucket_hat = (n_bin  * bin    + prior_fills * pooled_hat   ) / (n_bin  + prior_fills)

where ``n`` is the effective count of the exponentially weighted mean (it saturates near
``half_life_fills / ln 2``).  The **premium** the quote model adds to that side's half spread is
``max(0, -bucket_hat)``.  With no fills the premium is ``prior_bps``.

The drift is measured from the traded mid at the instant the strategy learned of the fill, so
the part of the move inside the venue's response latency is not seen; at horizons of a second
or more that is a small part.
"""

from __future__ import annotations

import math
from collections import deque

__all__ = ["AdverseSelectionBook"]


class _Cell:
    __slots__ = ("m", "n")

    def __init__(self) -> None:
        self.m = 0.0
        self.n = 0.0


class AdverseSelectionBook:
    """Per-side, per-state-bucket EWMA of post-fill drift with shrinkage (module docstring)."""

    def __init__(
        self,
        *,
        horizon_ns: int,
        prior_bps: float = 0.0,
        half_life_fills: float = 20.0,
        buckets: int = 3,
        prior_fills: float = 4.0,
    ) -> None:
        if isinstance(horizon_ns, bool) or not isinstance(horizon_ns, int) or horizon_ns < 1:
            raise ValueError("horizon_ns must be a positive integer")
        if isinstance(buckets, bool) or not isinstance(buckets, int) or buckets < 1:
            raise ValueError("buckets must be a positive integer")
        for name, value, low in (
            ("prior_bps", prior_bps, 0.0),
            ("half_life_fills", half_life_fills, 0.0),
            ("prior_fills", prior_fills, 0.0),
        ):
            if not (isinstance(value, int | float) and math.isfinite(value) and value >= low):
                raise ValueError(f"{name} must be a finite number >= 0")
        if half_life_fills <= 0:
            raise ValueError("half_life_fills must be positive")
        self.horizon_ns = horizon_ns
        self.prior_bps = float(prior_bps)
        self.prior_fills = float(prior_fills)
        self.buckets = buckets
        self.half_life_fills = float(half_life_fills)
        self._decay = 0.5 ** (1.0 / half_life_fills)
        self._pool = {1: _Cell(), -1: _Cell()}
        self._bins = {1: [_Cell() for _ in range(buckets)], -1: [_Cell() for _ in range(buckets)]}
        self._pending: deque[tuple[int, int, float, int]] = deque()
        self.scored = 0

    def set_half_life(self, half_life_fills: float) -> None:
        if not (math.isfinite(half_life_fills) and half_life_fills > 0):
            raise ValueError("half_life_fills must be positive")
        self.half_life_fills = float(half_life_fills)
        self._decay = 0.5 ** (1.0 / half_life_fills)

    def bucket(self, x: float) -> int:
        """The bin of the state ``x`` (clipped to ``[-1, 1]``; NaN falls in the middle)."""
        if not x == x:
            return self.buckets // 2
        x = -1.0 if x < -1.0 else 1.0 if x > 1.0 else x
        return min(self.buckets - 1, int((x + 1.0) * 0.5 * self.buckets))

    def on_fill(self, now: int, side: int, mid: float, state: float) -> None:
        """A fill on ``side`` (+1 buy, -1 sell) learned at ``now`` with the traded ``mid``."""
        self._pending.append((now, 1 if side > 0 else -1, mid, self.bucket(state)))

    def mature(self, now: int, mid: float) -> int:
        """Score the fills at least ``horizon_ns`` old against ``mid``; returns how many."""
        pending = self._pending
        done = 0
        while pending and now - pending[0][0] >= self.horizon_ns:
            _, side, mid0, bin_ = pending.popleft()
            drift = side * (mid / mid0 - 1.0) * 1e4
            for cell in (self._pool[side], self._bins[side][bin_]):
                cell.n = cell.n * self._decay + 1.0
                cell.m += (drift - cell.m) / cell.n
            done += 1
        self.scored += done
        return done

    def drift(self, side: int, state: float) -> float:
        """The shrunk mean drift (bps) of fills on ``side`` in the bin of ``state``."""
        k0 = self.prior_fills
        side = 1 if side > 0 else -1
        pool = self._pool[side]
        if pool.n + k0 > 0:
            pooled = (pool.n * pool.m - k0 * self.prior_bps) / (pool.n + k0)
        else:  # no fill and no prior weight: the prior alone
            pooled = -self.prior_bps
        cell = self._bins[side][self.bucket(state)]
        if cell.n + k0 <= 0:
            return pooled
        return (cell.n * cell.m + k0 * pooled) / (cell.n + k0)

    def premium(self, side: int, state: float) -> float:
        """The spread premium (bps, >= 0) for ``side`` in the bin of ``state``."""
        return max(0.0, -self.drift(side, state))

    def count(self, side: int, state: float) -> float:
        """The effective number of scored fills behind the bin of ``state`` on ``side``."""
        return self._bins[1 if side > 0 else -1][self.bucket(state)].n
