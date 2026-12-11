"""Engine-side adapter of the market-making kit: raw prices and trades in, signal samples out.

:class:`SignalFeed` drives :class:`vietquant.hft.alpha.SignalEngine` from what a quoting
strategy can see at each wake-up: the traded book's touch (prices in ticks, sizes in lots), the
reference book's touch, and the trades since the last wake-up.  The tick simulator's maker and the
event runtime's maker both call it with the same integers, so the two compute the same signals.

Touch moves are turned into the level events the engine expects in an order that gives the
exact best-level order-flow imbalance of Cont, Kukanov and Stoikov: on a side whose best price
changes, the new level is set before the old one is deleted, and the side that makes room goes
first.  Only the touch is fed, so ``ofi`` here is the best-level one, ``queue_imbalance`` the
best-level one, and ``trade_imbalance`` the signed trade volume of the window.
"""

from __future__ import annotations

from vietquant.hft import events as ev
from vietquant.hft.alpha import SignalConfig, SignalEngine
from vietquant.hft.events import Event

__all__ = ["SignalFeed"]


class SignalFeed:
    """A :class:`SignalEngine` on a time grid fed from touches and trades.

    Call order at a wake-up at time ``now``: :meth:`advance` first (it samples the grid times up
    to ``now`` from the state *before* this wake-up's events), then :meth:`touch`, :meth:`ref`
    and :meth:`trade` with what arrived.
    """

    def __init__(self, signals: tuple[str, ...], *, sample_ms: int = 100, window_ms: int = 1000):
        self.config = SignalConfig(
            signals=signals, sample_ms=sample_ms, window_ms=window_ms, fit_s=1.0
        )
        self.engine = SignalEngine(self.config)
        self._tb = (0, 0, 0, 0)
        self._rb = (0, 0)
        self._next: int | None = None
        self.samples = 0

    def advance(self, now: int) -> tuple[int, dict[str, float]] | None:
        """Sample every grid time up to ``now``: ``(grid time, values)`` of the last sample, or
        ``None`` when no grid time passed (or the book has not had both sides yet).  The values
        describe the state before the events of this wake-up, i.e. at the grid time."""
        engine = self.engine
        origin = engine.origin_ns
        if origin is None:
            return None
        step = self.config.step_ns
        if self._next is None:
            engine.sample(origin)  # the first call only starts the grid
            self._next = origin + step
        out = None
        while self._next <= now:
            ts = self._next
            result = engine.sample(ts)
            self._next += step
            if result is not None:
                out = (ts, result[2])
                self.samples += 1
        return out

    def touch(self, ts: int, bid_px: int, bid_q: int, ask_px: int, ask_q: int) -> None:
        """The traded book's touch (ticks and lots; a size of 0 is an empty side)."""
        new = (bid_px, bid_q, ask_px, ask_q)
        old = self._tb
        if new == old:
            return
        self._tb = new
        on_event = self.engine.on_event
        up = (bid_q > 0 and bid_px > old[0]) or (ask_q > 0 and ask_px > old[2])
        sides = (
            ((-1, old[2], old[3], ask_px, ask_q), (1, old[0], old[1], bid_px, bid_q))
            if up
            else ((1, old[0], old[1], bid_px, bid_q), (-1, old[2], old[3], ask_px, ask_q))
        )
        for side, old_px, old_q, px, q in sides:
            if q > 0 and (px != old_px or q != old_q):
                on_event(Event(ev.DEPTH, ts, ts, side, px, q))
            if old_q > 0 and (px != old_px or q == 0):
                on_event(Event(ev.DEPTH, ts, ts, side, old_px, 0))

    def ref(self, ts: int, bid_px: int, ask_px: int) -> None:
        """The reference book's touch (ticks); only its mid is used."""
        new = (bid_px, ask_px)
        if new == self._rb:
            return
        self._rb = new
        on_ref = self.engine.on_ref_event
        on_ref(Event(ev.CLEAR, ts, ts, 0, 0, 0))
        on_ref(Event(ev.DEPTH, ts, ts, 1, bid_px, 1))
        on_ref(Event(ev.DEPTH, ts, ts, -1, ask_px, 1))

    def trade(self, ts: int, side: int, qty: int) -> None:
        """A trade of ``qty`` lots; ``side`` is the aggressor (+1 buyer)."""
        if qty > 0 and side != 0:
            self.engine.on_event(Event(ev.TRADE, ts, ts, 1 if side > 0 else -1, 0, qty))
