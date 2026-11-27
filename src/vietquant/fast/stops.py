"""Stop-loss, take-profit, trailing-stop and time-stop rules for the vectorised engine.

The rules follow the repository's conditional-order contract for bar data (the same one the
event engine and the triple-barrier labels use):

* A stop is first eligible on the bar **after** the one whose open filled the entry; stop
  distances are read at the decision bar and frozen for the life of the position.
* A sell stop (long position) triggers when ``low <= level``; the mirror for a cover stop
  (short) is ``high >= level``.  A take-profit triggers when ``high >= level`` (short:
  ``low <= level``).
* **Gap rule**: when the bar's open is already beyond the level the order fills at the
  ``open``, otherwise at the level.  Stop-type exits then pay the slippage (adversely, clamped
  into ``[low, high]``); a take-profit is a resting limit and fills with no slippage.
* **Trailing stop**: ``level = best - offset`` where ``best`` is the highest high of the
  *completed* bars since entry (lowest low for a short), so the bar being checked never raises
  its own stop.  With ``tsl_activation`` the trail starts once a completed bar's extreme has
  moved that far in the position's favour.  When both the fixed stop and the trail are set,
  the one nearer to the price (the more protective level) is the stop.
* **Both hit in one bar**: pessimistic.  The stop wins, unless the open already crossed the
  take-profit, in which case the take-profit fills at the open.
* ``time_bars`` closes the position at the next open after the position has been held for that
  many completed bars.

Everything is plain numpy over ``(P, N)`` arrays (parameter sets by symbols).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from vietquant.fast._np import np

#: exit reasons, in the order of the integer codes stored in trade records
REASONS = ("signal", "sl", "tp", "tsl", "time", "open")
SIGNAL, SL, TP, TSL, TIME, OPEN = range(6)

_DELTAS = ("percent", "absolute")


@dataclass(frozen=True, slots=True, eq=False)
class StopSpec:
    """Exit rules for every position of a :func:`~vietquant.fast.portfolio.from_signals` run.

    ``sl``/``tp``/``tsl``/``tsl_activation`` are distances from the entry price (``delta=
    "percent"``: a fraction such as ``0.05``; ``"absolute"``: price units).  Each may be a
    scalar, a length-``P`` array (one value per parameter set) or an array broadcastable to
    ``(P, T, N)``; ``NaN`` disables the rule for that cell.  ``time_bars`` is the holding
    period in bars.  ``None`` disables a rule.
    """

    sl: Any = None
    tp: Any = None
    tsl: Any = None
    tsl_activation: Any = None
    time_bars: Any = None
    delta: str = "percent"

    def __post_init__(self) -> None:
        if self.delta not in _DELTAS:
            raise ValueError(f"delta must be one of {_DELTAS}")
        if self.tsl_activation is not None and self.tsl is None:
            raise ValueError("tsl_activation needs tsl")
        for name in ("sl", "tp", "tsl", "tsl_activation", "time_bars"):
            value = getattr(self, name)
            if value is None:
                continue
            array = np.asarray(value, dtype=np.float64)
            finite = array[~np.isnan(array)]
            if np.isinf(array).any() or (finite <= 0).any():
                raise ValueError(f"{name} must be positive and finite (NaN disables a cell)")
            if name == "time_bars" and (finite != np.floor(finite)).any():
                raise ValueError("time_bars must be whole bars")

    @property
    def enabled(self) -> bool:
        """Whether any rule is set."""
        return any(
            getattr(self, n) is not None for n in ("sl", "tp", "tsl", "tsl_activation", "time_bars")
        )

    @property
    def needs_ohlc(self) -> bool:
        """Intrabar rules need the bar's high and low (a time stop alone does not)."""
        return any(getattr(self, n) is not None for n in ("sl", "tp", "tsl"))


def intrabar_exits(
    *,
    percent: bool,
    held: Any,
    entry: Any,
    best: Any,
    sl: Any,
    tp: Any,
    tsl: Any,
    activation: Any,
    open_: Any,
    high: Any,
    low: Any,
    armed: Any,
    has_sl: bool = True,
    has_tp: bool = True,
    has_tsl: bool = True,
) -> tuple[Any, Any, Any, Any]:
    """Which positions exit inside this bar, and at what price.

    All arguments are ``(P, N)`` (``open_``/``high``/``low`` ``(N,)``).  ``held`` is the signed
    share count, ``entry`` the average entry price, ``best`` the favourable extreme of the
    completed bars since entry, ``sl``/``tp``/``tsl``/``activation`` the frozen distances
    (``NaN`` = off) and ``armed`` the positions old enough to be checked.  Returns
    ``(exit_mask, base_price, reason, slipped)``: ``slipped`` marks fills that pay slippage
    (stop-type orders); the take-profit does not.
    """
    side = np.sign(held)
    nan = np.full(held.shape, np.nan)
    if has_sl:
        sl_level = entry - side * (sl * entry if percent else sl)
        u_sl = side * sl_level
    else:
        u_sl = nan
    if has_tsl:
        active = np.ones(held.shape, dtype=bool)
        if not np.isnan(activation).all():
            act_level = entry + side * (activation * entry if percent else activation)
            active = np.isnan(activation) | (side * (best - act_level) >= 0)
        tsl_off = tsl * best if percent else tsl
        u_tsl = np.where(active, side * (best - side * tsl_off), np.nan)
        trail_wins = ~np.isnan(u_tsl) & (np.isnan(u_sl) | (u_tsl > u_sl))
        stop_level = side * np.fmax(u_sl, u_tsl)
    else:
        trail_wins = np.zeros(held.shape, dtype=bool)
        stop_level = side * u_sl
    adverse = np.where(side > 0, low, high)
    stop_hit = armed & (side * (stop_level - adverse) >= 0)
    stop_gap = side * (stop_level - open_) >= 0
    if not has_tp:
        price = np.where(stop_gap, open_, stop_level)
        reason = np.where(trail_wins, TSL, SL)
        return stop_hit, price, reason, stop_hit
    tp_level = entry + side * (tp * entry if percent else tp)
    favourable = np.where(side > 0, high, low)
    tp_hit = armed & (side * (favourable - tp_level) >= 0)
    tp_gap = side * (open_ - tp_level) >= 0
    use_tp = tp_hit & (tp_gap | ~stop_hit)
    use_stop = stop_hit & ~use_tp
    price = np.where(
        use_tp,
        np.where(tp_gap, open_, tp_level),
        np.where(stop_gap, open_, stop_level),
    )
    reason = np.where(use_tp, TP, np.where(trail_wins, TSL, SL))
    return use_tp | use_stop, price, reason, use_stop
