"""Candlestick pattern recognition (the common TA-Lib ``CDL*`` family), causal and pure Python.

Every pattern is available as ``cdl_<name>(open, high, low, close) -> list[int]`` (also through
:func:`detect` / :func:`detect_all` and as a ``cdl_<name>`` feature in
:func:`vietquant.features.compute_features`).  Output is TA-Lib compatible: ``+100`` bullish,
``-100`` bearish, ``0`` none; the signal at index ``i`` uses bars ``<= i`` only and is reported
on the bar that completes the pattern.

Candle measures (for one bar ``j``): real body ``|c - o|``, upper shadow ``h - max(o, c)``, lower
shadow ``min(o, c) - l``, range ``h - l``; white means ``c >= o``.  Thresholds are TA-Lib's
defaults, each a factor times a trailing average over the bars *before* the bar tested
(``period`` 0 means the bar's own measure):

=================  ==========  =======  ======================================
setting            average of  period   factor
=================  ==========  =======  ======================================
BodyLong           real body   10       1.0
BodyVeryLong       real body   10       3.0
BodyShort          real body   10       1.0
BodyDoji           range       10       0.1
ShadowLong         real body   0        1.0 (of the bar's own body)
ShadowVeryLong     real body   0        2.0
ShadowShort        shadows     10       1.0 (mean of upper and lower shadow)
ShadowVeryShort    range       10       0.1
Near / Far / Equal range       5        0.2 / 0.6 / 0.05
=================  ==========  =======  ======================================

The first signal appears once ``10`` bars of history precede the pattern's first candle (so index
``9 + bars``); TA-Lib's per-pattern look-back is sometimes shorter.  On a 20,000-candle random
sample the signs equal TA-Lib 0.8.3's for all 38 patterns (``tests/test_indicators_talib.py``);
TA-Lib's ``+/-200`` strength is reported as ``+/-100``.  Like TA-Lib they are rule-based
heuristics, not statistical claims.  Bars must satisfy ``low <= min(o, c)`` and
``high >= max(o, c)``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

__all__ = ["PATTERNS", "Pattern", "detect", "detect_all", "pattern_names"]

_PERIOD = 10

# (range kind, period, factor)
_BODY_LONG = ("body", 10, 1.0)
_BODY_SHORT = ("body", 10, 1.0)
_BODY_DOJI = ("hl", 10, 0.1)
_SHADOW_LONG = ("body", 0, 1.0)
_SHADOW_VERY_LONG = ("body", 0, 2.0)
_SHADOW_SHORT = ("shadows", 10, 1.0)
_SHADOW_VERY_SHORT = ("hl", 10, 0.1)
_NEAR = ("hl", 5, 0.2)
_FAR = ("hl", 5, 0.6)
_EQUAL = ("hl", 5, 0.05)


class _Candles:
    __slots__ = ("c", "color", "h", "hl", "low", "o", "pre", "body", "lower", "upper")

    def __init__(
        self, o: Sequence[float], h: Sequence[float], low: Sequence[float], c: Sequence[float]
    ):
        self.o, self.h, self.low, self.c = o, h, low, c
        n = len(o)
        self.body = [abs(c[i] - o[i]) for i in range(n)]
        self.upper = [h[i] - max(o[i], c[i]) for i in range(n)]
        self.lower = [min(o[i], c[i]) - low[i] for i in range(n)]
        self.hl = [h[i] - low[i] for i in range(n)]
        self.color = [1 if c[i] >= o[i] else -1 for i in range(n)]
        shadows = [self.upper[i] + self.lower[i] for i in range(n)]
        self.pre = {}
        for kind, values in (("body", self.body), ("hl", self.hl), ("shadows", shadows)):
            acc = [0.0]
            for v in values:
                acc.append(acc[-1] + v)
            self.pre[kind] = acc

    def avg(self, setting: tuple[str, int, float], j: int) -> float:
        kind, period, factor = setting
        if period == 0:
            ref = self.body[j] if kind == "body" else self.hl[j]
        else:
            acc = self.pre[kind]
            ref = (acc[j] - acc[j - period]) / period
        return factor * ref / (2.0 if kind == "shadows" else 1.0)

    # --- shared predicates -------------------------------------------------
    def top(self, j: int) -> float:
        return max(self.o[j], self.c[j])

    def bottom(self, j: int) -> float:
        return min(self.o[j], self.c[j])

    def long_body(self, j: int) -> bool:
        return self.body[j] > self.avg(_BODY_LONG, j)

    def short_body(self, j: int) -> bool:
        return self.body[j] <= self.avg(_BODY_SHORT, j)

    def doji(self, j: int) -> bool:
        return self.body[j] <= self.avg(_BODY_DOJI, j)

    def marubozu(self, j: int) -> bool:
        return (
            self.long_body(j)
            and self.upper[j] < self.avg(_SHADOW_VERY_SHORT, j)
            and self.lower[j] < self.avg(_SHADOW_VERY_SHORT, j)
        )

    def gap_up(self, j: int, k: int) -> bool:
        """Real body of ``j`` entirely above that of ``k``."""
        return self.bottom(j) > self.top(k)

    def gap_down(self, j: int, k: int) -> bool:
        return self.top(j) < self.bottom(k)

    def harami(self, j: int, k: int) -> bool:
        """Real body of ``j`` strictly inside that of ``k``."""
        return self.top(j) < self.top(k) and self.bottom(j) > self.bottom(k)


Rule = Callable[[_Candles, int], int]


@dataclass(frozen=True, slots=True)
class Pattern:
    """A registered pattern: ``name``, number of candles, one-line ``description``, rule."""

    name: str
    bars: int
    description: str
    rule: Rule


PATTERNS: dict[str, Pattern] = {}


def _register(name: str, bars: int, description: str) -> Callable[[Rule], Rule]:
    def wrap(rule: Rule) -> Rule:
        PATTERNS[name] = Pattern(name, bars, description, rule)
        return rule

    return wrap


# --------------------------------------------------------------------------- one candle


@_register("doji", 1, "real body no larger than 10% of the average range")
def _doji(c: _Candles, i: int) -> int:
    return 100 if c.doji(i) else 0


@_register("dragonfly_doji", 1, "doji with no upper and a real lower shadow")
def _dragonfly(c: _Candles, i: int) -> int:
    vs = c.avg(_SHADOW_VERY_SHORT, i)
    return 100 if c.doji(i) and c.upper[i] < vs and c.lower[i] > vs else 0


@_register("gravestone_doji", 1, "doji with no lower and a real upper shadow")
def _gravestone(c: _Candles, i: int) -> int:
    vs = c.avg(_SHADOW_VERY_SHORT, i)
    return 100 if c.doji(i) and c.lower[i] < vs and c.upper[i] > vs else 0


@_register("long_legged_doji", 1, "doji with at least one long shadow")
def _long_legged(c: _Candles, i: int) -> int:
    long_ = c.avg(_SHADOW_LONG, i)
    return 100 if c.doji(i) and (c.lower[i] > long_ or c.upper[i] > long_) else 0


@_register("rickshaw_man", 1, "long-legged doji with the body near the middle of the range")
def _rickshaw(c: _Candles, i: int) -> int:
    long_, near = c.avg(_SHADOW_LONG, i), c.avg(_NEAR, i)
    mid = c.low[i] + c.hl[i] / 2.0
    ok = (
        c.doji(i)
        and c.lower[i] > long_
        and c.upper[i] > long_
        and c.bottom(i) <= mid + near
        and c.top(i) >= mid - near
    )
    return 100 if ok else 0


@_register("takuri", 1, "dragonfly doji with a very long lower shadow")
def _takuri(c: _Candles, i: int) -> int:
    vs = c.avg(_SHADOW_VERY_SHORT, i)
    ok = c.doji(i) and c.upper[i] < vs and c.lower[i] > c.avg(_SHADOW_VERY_LONG, i)
    return 100 if ok else 0


@_register("marubozu", 1, "long body without shadows (sign = candle colour)")
def _marubozu(c: _Candles, i: int) -> int:
    return 100 * c.color[i] if c.marubozu(i) else 0


@_register("closing_marubozu", 1, "long body with no shadow on the closing side")
def _closing_marubozu(c: _Candles, i: int) -> int:
    if not c.long_body(i):
        return 0
    vs = c.avg(_SHADOW_VERY_SHORT, i)
    if c.color[i] == 1 and c.upper[i] < vs:
        return 100
    if c.color[i] == -1 and c.lower[i] < vs:
        return -100
    return 0


@_register("belt_hold", 1, "long body opening at its extreme (white: no lower shadow)")
def _belt_hold(c: _Candles, i: int) -> int:
    if not c.long_body(i):
        return 0
    vs = c.avg(_SHADOW_VERY_SHORT, i)
    if c.color[i] == 1 and c.lower[i] < vs:
        return 100
    if c.color[i] == -1 and c.upper[i] < vs:
        return -100
    return 0


@_register("spinning_top", 1, "short body with shadows longer than the body (sign = colour)")
def _spinning_top(c: _Candles, i: int) -> int:
    ok = c.body[i] < c.avg(_BODY_SHORT, i) and c.upper[i] > c.body[i] and c.lower[i] > c.body[i]
    return 100 * c.color[i] if ok else 0


@_register("high_wave", 1, "short body with very long shadows on both sides (sign = colour)")
def _high_wave(c: _Candles, i: int) -> int:
    vl = c.avg(_SHADOW_VERY_LONG, i)
    ok = c.short_body(i) and c.upper[i] > vl and c.lower[i] > vl
    return 100 * c.color[i] if ok else 0


@_register("long_line", 1, "long body with short shadows (sign = colour)")
def _long_line(c: _Candles, i: int) -> int:
    s = c.avg(_SHADOW_SHORT, i)
    ok = c.long_body(i) and c.upper[i] < s and c.lower[i] < s
    return 100 * c.color[i] if ok else 0


@_register("short_line", 1, "short body with short shadows (sign = colour)")
def _short_line(c: _Candles, i: int) -> int:
    s = c.avg(_SHADOW_SHORT, i)
    ok = c.short_body(i) and c.upper[i] < s and c.lower[i] < s
    return 100 * c.color[i] if ok else 0


# --------------------------------------------------------------------------- two candles


def _hammer_shape(c: _Candles, i: int) -> bool:
    return (
        c.short_body(i)
        and c.lower[i] > c.avg(_SHADOW_LONG, i)
        and c.upper[i] < c.avg(_SHADOW_VERY_SHORT, i)
    )


@_register("hammer", 2, "small body, long lower shadow, after a decline (body near the prior low)")
def _hammer(c: _Candles, i: int) -> int:
    ok = _hammer_shape(c, i) and c.bottom(i) <= c.low[i - 1] + c.avg(_NEAR, i - 1)
    return 100 if ok else 0


@_register("hanging_man", 2, "hammer shape after an advance (body near the prior high)")
def _hanging_man(c: _Candles, i: int) -> int:
    ok = _hammer_shape(c, i) and c.bottom(i) >= c.h[i - 1] - c.avg(_NEAR, i - 1)
    return -100 if ok else 0


def _inverted_shape(c: _Candles, i: int) -> bool:
    return (
        c.short_body(i)
        and c.upper[i] > c.avg(_SHADOW_LONG, i)
        and c.lower[i] < c.avg(_SHADOW_VERY_SHORT, i)
    )


@_register("inverted_hammer", 2, "small body, long upper shadow, body gapping below the prior body")
def _inverted_hammer(c: _Candles, i: int) -> int:
    return 100 if _inverted_shape(c, i) and c.gap_down(i, i - 1) else 0


@_register("shooting_star", 2, "small body, long upper shadow, body gapping above the prior body")
def _shooting_star(c: _Candles, i: int) -> int:
    return -100 if _inverted_shape(c, i) and c.gap_up(i, i - 1) else 0


@_register("engulfing", 2, "real body engulfs the prior opposite-colour body")
def _engulfing(c: _Candles, i: int) -> int:
    o, cl, po, pc = c.o[i], c.c[i], c.o[i - 1], c.c[i - 1]
    if c.color[i] == 1 and c.color[i - 1] == -1 and cl >= po and o <= pc and (cl > po or o < pc):
        return 100
    if c.color[i] == -1 and c.color[i - 1] == 1 and o >= pc and cl <= po and (o > pc or cl < po):
        return -100
    return 0


@_register(
    "harami", 2, "short body strictly inside a long prior body (sign opposes the prior colour)"
)
def _harami(c: _Candles, i: int) -> int:
    ok = c.long_body(i - 1) and c.short_body(i) and c.harami(i, i - 1)
    return -100 * c.color[i - 1] if ok else 0


@_register("harami_cross", 2, "doji strictly inside a long prior body")
def _harami_cross(c: _Candles, i: int) -> int:
    ok = c.long_body(i - 1) and c.doji(i) and c.harami(i, i - 1)
    return -100 * c.color[i - 1] if ok else 0


@_register(
    "piercing", 2, "long black then long white opening below the low and closing above the midpoint"
)
def _piercing(c: _Candles, i: int) -> int:
    ok = (
        c.color[i - 1] == -1
        and c.long_body(i - 1)
        and c.color[i] == 1
        and c.long_body(i)
        and c.o[i] < c.low[i - 1]
        and c.c[i] < c.o[i - 1]
        and c.c[i] > c.c[i - 1] + c.body[i - 1] * 0.5
    )
    return 100 if ok else 0


@_register(
    "dark_cloud_cover",
    2,
    "long white then black opening above the high and closing below the midpoint",
)
def _dark_cloud(c: _Candles, i: int) -> int:
    ok = (
        c.color[i - 1] == 1
        and c.long_body(i - 1)
        and c.color[i] == -1
        and c.o[i] > c.h[i - 1]
        and c.c[i] > c.o[i - 1]
        and c.c[i] < c.c[i - 1] - c.body[i - 1] * 0.5
    )
    return -100 if ok else 0


@_register("doji_star", 2, "long candle followed by a doji gapping away from its body")
def _doji_star(c: _Candles, i: int) -> int:
    if not (c.long_body(i - 1) and c.doji(i)):
        return 0
    if c.color[i - 1] == 1 and c.gap_up(i, i - 1):
        return -100
    if c.color[i - 1] == -1 and c.gap_down(i, i - 1):
        return 100
    return 0


@_register("kicking", 2, "opposite-colour marubozu pair with a price gap between them")
def _kicking(c: _Candles, i: int) -> int:
    if not (c.marubozu(i - 1) and c.marubozu(i)) or c.color[i] == c.color[i - 1]:
        return 0
    if c.color[i - 1] == -1 and c.low[i] > c.h[i - 1]:
        return 100
    if c.color[i - 1] == 1 and c.h[i] < c.low[i - 1]:
        return -100
    return 0


@_register("kicking_by_length", 2, "kicking whose direction is the colour of the longer marubozu")
def _kicking_by_length(c: _Candles, i: int) -> int:
    if _kicking(c, i) == 0:
        return 0
    return 100 * c.color[i if c.body[i] > c.body[i - 1] else i - 1]


@_register("matching_low", 2, "two black candles closing at the same level")
def _matching_low(c: _Candles, i: int) -> int:
    eq = c.avg(_EQUAL, i - 1)
    ok = c.color[i - 1] == -1 and c.color[i] == -1 and abs(c.c[i] - c.c[i - 1]) <= eq
    return 100 if ok else 0


@_register("homing_pigeon", 2, "long black then a short black candle inside its body")
def _homing_pigeon(c: _Candles, i: int) -> int:
    ok = (
        c.color[i - 1] == -1
        and c.color[i] == -1
        and c.long_body(i - 1)
        and c.short_body(i)
        and c.o[i] < c.o[i - 1]
        and c.c[i] > c.c[i - 1]
    )
    return 100 if ok else 0


# --------------------------------------------------------------------------- three candles


def _star(c: _Candles, i: int, doji_star: bool, penetration: float) -> int:
    first, mid = i - 2, i - 1
    small = c.doji(mid) if doji_star else c.short_body(mid)
    if not (c.long_body(first) and small and c.body[i] > c.avg(_BODY_SHORT, i)):
        return 0
    if (
        c.color[first] == -1
        and c.gap_down(mid, first)
        and c.color[i] == 1
        and c.c[i] > c.c[first] + c.body[first] * penetration
    ):
        return 100
    if (
        c.color[first] == 1
        and c.gap_up(mid, first)
        and c.color[i] == -1
        and c.c[i] < c.c[first] - c.body[first] * penetration
    ):
        return -100
    return 0


@_register(
    "morning_star", 3, "long black, gapping short body, white closing above 30% of the first body"
)
def _morning_star(c: _Candles, i: int) -> int:
    return max(_star(c, i, False, 0.3), 0)


@_register(
    "evening_star", 3, "long white, gapping short body, black closing below 30% of the first body"
)
def _evening_star(c: _Candles, i: int) -> int:
    return min(_star(c, i, False, 0.3), 0)


@_register("morning_doji_star", 3, "morning star whose middle candle is a doji")
def _morning_doji_star(c: _Candles, i: int) -> int:
    return max(_star(c, i, True, 0.3), 0)


@_register("evening_doji_star", 3, "evening star whose middle candle is a doji")
def _evening_doji_star(c: _Candles, i: int) -> int:
    return min(_star(c, i, True, 0.3), 0)


@_register(
    "three_white_soldiers",
    3,
    "three rising white candles opening inside the prior body, short upper shadows",
)
def _soldiers(c: _Candles, i: int) -> int:
    a, b = i - 2, i - 1
    if not all(c.color[j] == 1 and c.upper[j] < c.avg(_SHADOW_VERY_SHORT, j) for j in (a, b, i)):
        return 0
    ok = (
        c.c[i] > c.c[b] > c.c[a]
        and c.o[b] > c.o[a]
        and c.o[b] <= c.c[a] + c.avg(_NEAR, a)
        and c.o[i] > c.o[b]
        and c.o[i] <= c.c[b] + c.avg(_NEAR, b)
        and c.body[b] > c.body[a] - c.avg(_FAR, a)
        and c.body[i] > c.body[b] - c.avg(_FAR, b)
        and c.body[i] > c.avg(_BODY_SHORT, i)
    )
    return 100 if ok else 0


@_register(
    "three_black_crows", 4, "white candle then three falling black candles with short lower shadows"
)
def _crows(c: _Candles, i: int) -> int:
    p, a, b = i - 3, i - 2, i - 1
    if not (c.color[p] == 1 and all(c.color[j] == -1 for j in (a, b, i))):
        return 0
    if not all(c.lower[j] < c.avg(_SHADOW_VERY_SHORT, j) for j in (a, b, i)):
        return 0
    ok = (
        c.o[b] < c.o[a]
        and c.o[b] > c.c[a]
        and c.o[i] < c.o[b]
        and c.o[i] > c.c[b]
        and c.h[p] > c.c[a]
        and c.c[a] > c.c[b] > c.c[i]
    )
    return -100 if ok else 0


@_register("three_inside", 3, "harami confirmed by a third candle closing beyond the first open")
def _three_inside(c: _Candles, i: int) -> int:
    a, b = i - 2, i - 1
    if not (c.long_body(a) and c.short_body(b) and c.harami(b, a)):
        return 0
    if c.color[a] == -1 and c.color[i] == 1 and c.c[i] > c.o[a]:
        return 100
    if c.color[a] == 1 and c.color[i] == -1 and c.c[i] < c.o[a]:
        return -100
    return 0


@_register(
    "three_outside", 3, "engulfing confirmed by a third candle closing further in its direction"
)
def _three_outside(c: _Candles, i: int) -> int:
    a, b = i - 2, i - 1
    if c.color[b] == 1 and c.color[a] == -1 and c.c[b] > c.o[a] and c.o[b] < c.c[a]:
        return 100 if c.c[i] > c.c[b] else 0
    if c.color[b] == -1 and c.color[a] == 1 and c.o[b] > c.c[a] and c.c[b] < c.o[a]:
        return -100 if c.c[i] < c.c[b] else 0
    return 0


@_register(
    "abandoned_baby", 3, "long candle, doji gapping fully away (shadows included), reversal candle"
)
def _abandoned_baby(c: _Candles, i: int) -> int:
    a, b = i - 2, i - 1
    if not (c.long_body(a) and c.doji(b) and c.long_body(i)):
        return 0
    if (
        c.color[a] == -1
        and c.color[i] == 1
        and c.h[b] < c.low[a]
        and c.low[i] > c.h[b]
        and c.c[i] > c.c[a] + c.body[a] * 0.3
    ):
        return 100
    if (
        c.color[a] == 1
        and c.color[i] == -1
        and c.low[b] > c.h[a]
        and c.h[i] < c.low[b]
        and c.c[i] < c.c[a] - c.body[a] * 0.3
    ):
        return -100
    return 0


@_register(
    "three_line_strike",
    4,
    "three same-colour advancing candles then an opposite candle engulfing them all",
)
def _three_line_strike(c: _Candles, i: int) -> int:
    p, a, b = i - 3, i - 2, i - 1
    color = c.color[b]
    if not (c.color[p] == c.color[a] == color == -c.color[i]):
        return 0
    if not (
        c.bottom(p) - c.avg(_NEAR, p) <= c.o[a] <= c.top(p) + c.avg(_NEAR, p)
        and c.bottom(a) - c.avg(_NEAR, a) <= c.o[b] <= c.top(a) + c.avg(_NEAR, a)
    ):
        return 0
    if color == 1 and c.c[b] > c.c[a] > c.c[p] and c.o[i] > c.c[b] and c.c[i] < c.o[p]:
        return 100
    if color == -1 and c.c[b] < c.c[a] < c.c[p] and c.o[i] < c.c[b] and c.c[i] > c.o[p]:
        return -100
    return 0


@_register("tristar", 3, "three dojis with the middle one gapping above or below both neighbours")
def _tristar(c: _Candles, i: int) -> int:
    a, b = i - 2, i - 1
    limit = c.avg(
        _BODY_DOJI, a
    )  # TA-Lib judges all three bodies against the first candle's average
    if not (c.body[a] <= limit and c.body[b] <= limit and c.body[i] <= limit):
        return 0
    if c.gap_up(b, a) and c.top(i) < c.top(b):
        return -100
    if c.gap_down(b, a) and c.bottom(i) > c.bottom(b):
        return 100
    return 0


# --------------------------------------------------------------------------- API


def pattern_names() -> tuple[str, ...]:
    """Registered pattern names (``cdl_<name>`` is the matching function / feature)."""
    return tuple(PATTERNS)


def _validate(
    open: Sequence[float], high: Sequence[float], low: Sequence[float], close: Sequence[float]
) -> int:
    n = len(open)
    if not (len(high) == len(low) == len(close) == n):
        raise ValueError("open, high, low and close must have equal length")
    for i in range(n):
        o, h, low_, c = open[i], high[i], low[i], close[i]
        if not all(isinstance(v, int | float) and math.isfinite(v) for v in (o, h, low_, c)):
            raise ValueError("candles must contain only finite numbers")
        if h < max(o, c) or low_ > min(o, c) or low_ > h:
            raise ValueError(f"inconsistent candle at index {i}: need low <= open/close <= high")
    return n


def _run(pattern: Pattern, candles: _Candles | None, n: int) -> list[int]:
    out = [0] * n
    if candles is None:
        return out
    for i in range(_PERIOD + pattern.bars - 1, n):
        out[i] = pattern.rule(candles, i)
    return out


def detect(
    name: str,
    open: Sequence[float],
    high: Sequence[float],
    low: Sequence[float],
    close: Sequence[float],
) -> list[int]:
    """Signal series of one pattern (``+100`` / ``-100`` / ``0``) aligned to the input."""
    return detect_all(open, high, low, close, [name])[name]


def detect_all(
    open: Sequence[float],
    high: Sequence[float],
    low: Sequence[float],
    close: Sequence[float],
    names: Sequence[str] | None = None,
) -> dict[str, list[int]]:
    """Signal series for ``names`` (default: every pattern); shares the candle statistics."""
    chosen = list(PATTERNS) if names is None else list(names)
    unknown = [name for name in chosen if name not in PATTERNS]
    if unknown:
        raise ValueError(
            f"unknown pattern(s) {', '.join(unknown)}; choose from {', '.join(PATTERNS)}"
        )
    n = _validate(open, high, low, close)
    candles = _Candles(open, high, low, close) if n else None
    return {name: _run(PATTERNS[name], candles, n) for name in chosen}


def _make(name: str) -> Callable[..., list[int]]:
    pattern = PATTERNS[name]

    def function(
        open: Sequence[float], high: Sequence[float], low: Sequence[float], close: Sequence[float]
    ) -> list[int]:
        return detect(name, open, high, low, close)

    function.__name__ = function.__qualname__ = f"cdl_{name}"
    function.__doc__ = (
        f"TA-Lib style ``CDL`` signal for {name.replace('_', ' ')}: {pattern.description}.\n\n"
        f"{pattern.bars} candle(s); returns +100 / -100 / 0 per bar."
    )
    return function


for _name in list(PATTERNS):
    globals()[f"cdl_{_name}"] = _make(_name)
    __all__.append(f"cdl_{_name}")
