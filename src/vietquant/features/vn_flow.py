"""Vietnam flow features: foreign net flow, foreign-room pressure and active buy ratio.

Same conventions as :mod:`vietquant.features.indicators`: plain float sequences in, a list the
same length out, entry ``i`` uses inputs ``0..i`` only (no look-ahead), warm-up and undefined
entries (zero denominators) are ``None``.  Inputs must be finite numbers; ``Decimal`` is
accepted and converted.  The inputs are the daily (or intraday) columns of
:class:`vietquant.data.fol.ForeignRoomRecord` and of the vendor feeds that publish them:

* **Foreign flow** - foreign buy/sell value or volume per bar (vnstock ``foreign_flow``,
  FiinQuantX ``fb``/``fs``/``fn``: foreign buy, sell and net value).
* **Active flow** - FiinQuantX ``bu``/``sd``: volume matched by an aggressive buyer / seller
  (https://docs.fiinquant.vn/fiinquant-en/historical-data-function.md).  The vendors' tick
  classification is proprietary; :func:`tick_rule_sides` and :func:`active_volumes` derive a
  comparable split from a trade tape with the classical *tick test* (Lee-Ready): a trade above
  the previous different price is buyer-initiated, below it seller-initiated, at the same price
  it takes the previous side.  That is an estimate, not the exchange's aggressor flag
  **[unverified against vendor values]**.
* **Room pressure** - the share of the foreign-ownership limit already used,
  ``1 - room / limit``: 0 with the whole limit free, 1 when foreign room is exhausted (foreign
  buy orders are then rejected, see :mod:`vietquant.data.fol`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from decimal import Decimal

Out = list[float | None]
Number = float | int | Decimal


def _window(window: int) -> int:
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise ValueError("window must be an integer >= 1")
    return window


def _floats(values: Sequence[Number], name: str) -> list[float]:
    out = []
    for v in values:
        if isinstance(v, bool) or v is None:
            raise ValueError(f"{name} must contain only finite numbers")
        f = float(v)
        if not math.isfinite(f):
            raise ValueError(f"{name} must contain only finite numbers")
        out.append(f)
    return out


def _same(**series: Sequence[object]) -> None:
    if len({len(v) for v in series.values()}) > 1:
        raise ValueError(
            "series must have equal length ("
            + ", ".join(f"{k}={len(v)}" for k, v in series.items())
            + ")"
        )


def _rolling_sum_exact(values: list[float], window: int) -> Out:
    # Plain re-summation avoids the drift of the running total on long, mixed-sign series.
    return [
        sum(values[i - window + 1 : i + 1]) if i >= window - 1 else None for i in range(len(values))
    ]


def foreign_net(buy: Sequence[Number], sell: Sequence[Number], window: int = 1) -> Out:
    """Rolling sum over ``window`` bars of foreign ``buy - sell`` (value or volume); with
    ``window=1`` the per-bar net."""
    _same(buy=buy, sell=sell)
    b, s = _floats(buy, "buy"), _floats(sell, "sell")
    return _rolling_sum_exact([x - y for x, y in zip(b, s, strict=True)], _window(window))


def foreign_net_ratio(
    buy: Sequence[Number],
    sell: Sequence[Number],
    traded: Sequence[Number],
    window: int = 1,
) -> Out:
    """Net foreign flow as a fraction of total traded value: ``sum(buy - sell) / sum(traded)``
    over ``window`` bars (``None`` when the traded sum is not positive)."""
    _same(buy=buy, sell=sell, traded=traded)
    w = _window(window)
    b, s, t = _floats(buy, "buy"), _floats(sell, "sell"), _floats(traded, "traded")
    if any(x < 0 for x in t):
        raise ValueError("traded must be nonnegative")
    net = _rolling_sum_exact([x - y for x, y in zip(b, s, strict=True)], w)
    total = _rolling_sum_exact(t, w)
    return [
        None if n is None or d is None or not d > 0 else n / d
        for n, d in zip(net, total, strict=True)
    ]


def room_pressure(room: Sequence[Number], limit: Sequence[Number] | Number) -> Out:
    """Share of the foreign-ownership limit used: ``1 - room / limit`` per bar.

    ``limit`` is the limit in the same unit as ``room`` (shares), either one number or one per
    bar (it changes with capital increases).  Rooms outside ``[0, limit]`` raise ``ValueError``.
    """
    r = _floats(room, "room")
    if isinstance(limit, Sequence):
        _same(room=room, limit=limit)
        lim = _floats(limit, "limit")
    else:
        lim = [float(limit)] * len(r)
    out: Out = []
    for x, cap in zip(r, lim, strict=True):
        if cap <= 0:
            out.append(None)
            continue
        if not 0 <= x <= cap:
            raise ValueError(f"room {x} outside [0, limit {cap}]")
        out.append(1.0 - x / cap)
    return out


def room_change(room: Sequence[Number], periods: int = 1) -> Out:
    """``room[i] - room[i - periods]``: negative when foreigners are absorbing room."""
    p = _window(periods)
    r = _floats(room, "room")
    return [r[i] - r[i - p] if i >= p else None for i in range(len(r))]


def active_buy_ratio(
    active_buy: Sequence[Number], active_sell: Sequence[Number], window: int = 1
) -> Out:
    """``sum(bu) / (sum(bu) + sum(sd))`` over ``window`` bars: 0.5 is balanced, above 0.5
    aggressive buying dominates (``None`` when both are zero)."""
    _same(active_buy=active_buy, active_sell=active_sell)
    w = _window(window)
    bu, sd = _floats(active_buy, "active_buy"), _floats(active_sell, "active_sell")
    if any(x < 0 for x in bu) or any(x < 0 for x in sd):
        raise ValueError("active volumes must be nonnegative")
    sb, ss = _rolling_sum_exact(bu, w), _rolling_sum_exact(sd, w)
    return [
        None if a is None or b is None or not a + b > 0 else a / (a + b)
        for a, b in zip(sb, ss, strict=True)
    ]


def active_net_flow(
    active_buy: Sequence[Number], active_sell: Sequence[Number], window: int = 1
) -> Out:
    """Rolling ``sum(bu - sd)``: signed aggressor volume."""
    return foreign_net(active_buy, active_sell, window)


def tick_rule_sides(prices: Sequence[Number]) -> list[int]:
    """Tick-test side of each trade: ``+1`` above the previous different price, ``-1`` below
    it, the previous side when the price is unchanged; the first trade is ``0`` (unknown)."""
    p = _floats(prices, "prices")
    sides: list[int] = []
    last_price: float | None = None
    side = 0
    for price in p:
        if price <= 0:
            raise ValueError("prices must be positive")
        if last_price is not None and price != last_price:
            side = 1 if price > last_price else -1
        sides.append(side)
        last_price = price
    return sides


def active_volumes(
    prices: Sequence[Number], volumes: Sequence[Number]
) -> tuple[float, float, float]:
    """``(active_buy, active_sell, unknown)`` volume of a tape under :func:`tick_rule_sides`."""
    _same(prices=prices, volumes=volumes)
    v = _floats(volumes, "volumes")
    if any(x < 0 for x in v):
        raise ValueError("volumes must be nonnegative")
    buy = sell = unknown = 0.0
    for side, vol in zip(tick_rule_sides(prices), v, strict=True):
        if side > 0:
            buy += vol
        elif side < 0:
            sell += vol
        else:
            unknown += vol
    return buy, sell, unknown


__all__ = [
    "active_buy_ratio",
    "active_net_flow",
    "active_volumes",
    "foreign_net",
    "foreign_net_ratio",
    "room_change",
    "room_pressure",
    "tick_rule_sides",
]
