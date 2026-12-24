"""Online fill intensity ``lambda(d) = A exp(-k d)`` from a maker's own quote exposure.

GLFT and Avellaneda-Stoikov need ``A`` and ``k``.  A maker can measure them from what it does:
for every second a quote rests at depth ``d`` from the traded mid it is *exposed* at that depth,
and every fill is a count at the depth the quote had.  :class:`OnlineIntensity` bins the
exposure by depth (``bin_bps``), keeps blocks of ``block_s`` seconds over a rolling
``window_s``, and refits at each block with :func:`vietquant.optimal.fit_intensity` (the
Poisson maximum likelihood: ``N_i ~ Poisson(T_i A e^{-k d_i})``).  Until the window holds
``min_fills`` fills at two or more depths, or when the fit fails or gives an implausible
``k``, :attr:`current` is ``None`` and the quote model falls back to its prior.

Units: depth in bps from the traded mid, time in seconds, so ``A`` is fills per second at zero
depth for one quote of the maker's order size and ``k`` is per bp, the units of
:mod:`vietquant.optimal.quote_models`.  Both sides are pooled (one symmetric intensity).
Quotes never rest far from the touch, so the fit only describes the depths the maker has used;
it identifies ``k`` only if the depth varies, which the basis and the alpha term do move a bit.
"""

from __future__ import annotations

import math
from collections import deque

from vietquant.optimal.market_making import fit_intensity

__all__ = ["OnlineIntensity"]

_NS = 1_000_000_000


class OnlineIntensity:
    """Rolling ``(A, k)`` fit from exposure and fills (module docstring)."""

    def __init__(
        self,
        *,
        window_s: float = 3600.0,
        block_s: float = 60.0,
        bin_bps: float = 0.5,
        min_fills: int = 30,
        max_depth_bps: float = 30.0,
    ) -> None:
        for name, value in (
            ("window_s", window_s),
            ("block_s", block_s),
            ("bin_bps", bin_bps),
            ("max_depth_bps", max_depth_bps),
        ):
            if not (isinstance(value, int | float) and math.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be a positive number")
        if block_s > window_s:
            raise ValueError("block_s must not exceed window_s")
        if isinstance(min_fills, bool) or not isinstance(min_fills, int) or min_fills < 2:
            raise ValueError("min_fills must be an integer >= 2")
        self.bin_bps = float(bin_bps)
        self.min_fills = min_fills
        self._block_ns = int(block_s * _NS)
        self._blocks_kept = max(1, int(window_s / block_s))
        self._max_bin = int(max_depth_bps / bin_bps)
        self._last_t: int | None = None
        self._last: tuple[float | None, float | None] = (None, None)
        self._block_start: int | None = None
        self._block: dict[int, list[float]] = {}  # bin -> [fills, seconds]
        self._blocks: deque[dict[int, list[float]]] = deque()
        self._total: dict[int, list[float]] = {}
        self.current: tuple[float, float] | None = None
        self.fits = 0
        self.failures = 0

    def _bin(self, depth: float) -> int | None:
        index = int(max(depth, 0.0) / self.bin_bps)
        return index if index <= self._max_bin else None

    def expose(self, now: int, bid_depth: float | None, ask_depth: float | None) -> None:
        """The depths (bps from the traded mid) of the maker's live quotes now; ``None`` for a
        side without a live quote.  The time since the previous call is credited to the
        previous depths."""
        if self._block_start is None:
            self._block_start = now
        if self._last_t is not None and now > self._last_t:
            seconds = (now - self._last_t) / _NS
            for depth in self._last:
                if depth is not None and (index := self._bin(depth)) is not None:
                    self._block.setdefault(index, [0.0, 0.0])[1] += seconds
        self._last_t = now
        self._last = (bid_depth, ask_depth)
        if now - self._block_start >= self._block_ns:
            self._close_block(now)

    def fill(self, side: int) -> None:
        """A fill of the quote on ``side`` (+1 bid, -1 ask), counted at the depth it last had."""
        depth = self._last[0 if side > 0 else 1]
        if depth is not None and (index := self._bin(depth)) is not None:
            self._block.setdefault(index, [0.0, 0.0])[0] += 1.0

    def _close_block(self, now: int) -> None:
        self._blocks.append(self._block)
        for index, (fills, seconds) in self._block.items():
            cell = self._total.setdefault(index, [0.0, 0.0])
            cell[0] += fills
            cell[1] += seconds
        self._block = {}
        self._block_start = now
        while len(self._blocks) > self._blocks_kept:
            for index, (fills, seconds) in self._blocks.popleft().items():
                cell = self._total[index]
                cell[0] -= fills
                cell[1] -= seconds
        self._refit()

    def _refit(self) -> None:
        bins = sorted((i, c) for i, c in self._total.items() if c[1] > 1e-9)
        if sum(max(c[0], 0.0) for _, c in bins) < self.min_fills:
            self.current = None
            return
        depths = [(i + 0.5) * self.bin_bps for i, _ in bins]
        counts = [max(c[0], 0.0) for _, c in bins]
        seconds = [c[1] for _, c in bins]
        try:
            fit = fit_intensity(depths, counts, seconds, method="mle")
        except ValueError:
            self.failures += 1
            self.current = None
            return
        if not (1e-3 <= fit.k <= 20.0 and 1e-6 <= fit.a <= 100.0):
            self.failures += 1
            self.current = None
            return
        self.current = (fit.a, fit.k)
        self.fits += 1
