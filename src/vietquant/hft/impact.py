"""Market-impact overlay for the replayed book (opt-in; default off, results unchanged).

A replayed feed ignores our orders: the same displayed liquidity can fill every crossing order we
send.  :class:`ImpactModel` switches on two effects, both on the **exchange** book only (the book
the matching engine uses; the strategy-visible local book still shows the feed):

* **Depletion.**  Every lot a taker fill of ours (market, marketable limit, IOC/FOK) takes from a
  level is removed from that level of the exchange book.  With ``recovery_ns`` the lots come back
  that many ns after the fill; a feed update of the same level (``DEPTH``/``SNAPSHOT``, or a
  ``CLEAR`` of its side) replaces the book with the feed's value and cancels the pending return.
  With ``recovery_ns=None`` the lots return only through a feed update of the level.  Later orders
  of ours therefore sweep a thinner book.  Our passive fills are not depleted: the feed's own
  size changes already contain the trades that filled them.  Own resting orders at a depleted or
  restored level see the change as an ordinary depth change, so their queue model accounts for it
  (a depth decrease moves ``front`` like a feed cancel, a return behind the queue never does).
* **Visible depletion** (``visible=True``).  The strategy-visible book shows each depletion and
  each return one feed latency after it happens on the exchange (the latency of the latest
  exchange-feed event: ``local_ts - exch_ts``, 0 before the first).  A local feed update of a
  level with exchange time ``tx`` drops the adjustments made before ``tx`` (the exchange book
  voided them then) and keeps later ones on top of the feed value.
* **Transient price impact** (Obizhaeva-Wang, exponential kernel).  A signed price displacement
  ``S`` in ticks moves with our taker volume: after a fill of ``n`` lots ``S += side * g * n`` and
  it decays as ``S(t) = S(t0) * exp(-(t - t0) / decay_ns)``.  A taker fill of ``n`` lots at book
  price
  ``p`` and time ``t`` executes at ``p + side * round(side * S(t-) + g * n / 2)`` ticks (``g`` =
  ``shift_ticks_per_lot``; half the instantaneous impact of the slice, as the average price of a
  linear-impact block); limit orders are never filled beyond their limit and the price stays
  at least 1 tick.  ``round`` is ``floor(x + 0.5)``, so half a tick rounds away from the touch
  for both sides and a sell mirrors a buy.

Needs a market-by-price feed with a non-L3 queue model (market-by-order tapes raise ``ValueError``).
The Rust core implements the same rules; :func:`exp_neg` uses only IEEE ``+ - * /`` so both give
bit-identical numbers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

# fdlibm constants: ``LN2_HI`` has trailing zero bits so ``k * LN2_HI`` is exact
_LN2_HI = 6.931471803691238e-01
_LN2_LO = 1.9082149292705877e-10
_INV_LN2 = 1.4426950408889634e00
_TERMS = 18


def exp_neg(x: float) -> float:
    """``exp(-x)`` for ``x >= 0`` from basic IEEE operations only (the Rust core mirrors it).

    Range reduction ``x = k ln2 + r`` and a Horner Taylor series of ``exp(-r)``; the result is
    scaled by the exact power ``2**-k``.  Relative error is a few ulp; ``0.0`` beyond ``x = 700``.
    """
    if x <= 0.0:
        return 1.0
    if x > 700.0:
        return 0.0
    k = math.floor(x * _INV_LN2 + 0.5)
    r = (x - k * _LN2_HI) - k * _LN2_LO
    p = 1.0
    for n in range(_TERMS, 0, -1):
        p = 1.0 + (-r / n) * p
    return math.ldexp(p, -k)


@dataclass(frozen=True)
class ImpactModel:
    """Parameters of the overlay (see the module docstring).

    ``recovery_ns``: ns until consumed lots return (``None``: only a feed update of the level
    returns them).  ``consume=False`` turns depletion off (price impact only).
    ``shift_ticks_per_lot`` (``g``) and ``decay_ns`` (the exponential decay time) define the
    transient price impact; ``shift_ticks_per_lot=0`` disables it.  ``visible=True`` also shows the
    depletion and its recovery in the strategy-visible book, one feed latency after they happen
    on the exchange (see the module docstring).
    """

    recovery_ns: int | None = None
    consume: bool = True
    shift_ticks_per_lot: float = 0.0
    decay_ns: int = 0
    visible: bool = False

    def __post_init__(self) -> None:
        if self.recovery_ns is not None and (
            isinstance(self.recovery_ns, bool)
            or not isinstance(self.recovery_ns, int)
            or self.recovery_ns < 1
        ):
            raise ValueError("impact.recovery_ns must be a positive integer (ns) or null")
        if not isinstance(self.consume, bool):
            raise ValueError("impact.consume must be true or false")
        g = self.shift_ticks_per_lot
        if isinstance(g, bool) or not isinstance(g, int | float) or not math.isfinite(g) or g < 0:
            raise ValueError("impact.shift_ticks_per_lot must be a finite number >= 0")
        object.__setattr__(self, "shift_ticks_per_lot", float(g))
        if isinstance(self.decay_ns, bool) or not isinstance(self.decay_ns, int):
            raise ValueError("impact.decay_ns must be an integer (ns)")
        if self.shift_ticks_per_lot > 0 and self.decay_ns < 1:
            raise ValueError("impact.decay_ns must be >= 1 when impact.shift_ticks_per_lot > 0")
        if self.decay_ns < 0:
            raise ValueError("impact.decay_ns must not be negative")
        if not isinstance(self.visible, bool):
            raise ValueError("impact.visible must be true or false")
        if self.visible and not self.consume:
            raise ValueError("impact.visible needs impact.consume=true")
        if not self.consume and self.shift_ticks_per_lot == 0:
            raise ValueError(
                "impact does nothing: set consume=true or impact.shift_ticks_per_lot > 0"
            )

    @classmethod
    def coerce(cls, value: Any) -> ImpactModel | None:
        """``None``, an :class:`ImpactModel` or a JSON-style dict (unknown keys are errors)."""
        if value is None or isinstance(value, cls):
            return value
        if not isinstance(value, dict):
            raise ValueError("impact must be an ImpactModel, a dict or null")
        names = {"recovery_ns", "consume", "shift_ticks_per_lot", "decay_ns", "visible"}
        extra = set(value) - names
        if extra:
            raise ValueError(f"impact: unknown keys {sorted(extra)}")
        return cls(**value)


__all__ = ["ImpactModel", "exp_neg"]
