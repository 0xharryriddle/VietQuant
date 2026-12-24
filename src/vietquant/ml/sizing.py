"""Bet sizing (López de Prado, *Advances in Financial ML*, ch. 10) and exposure budgets.

Probabilities to sizes, sizes to positions:

* :func:`bet_size_probability` / :func:`bet_sizes_probability` - the size of a bet from the
  classifier's probability ``p`` of the predicted class: ``z = (p - 1/K) / sqrt(p (1 - p))`` and
  ``m = side * (2 Phi(z) - 1)`` with ``K`` classes; ``p = 1/K`` gives 0 and ``p -> 1`` gives
  ``+/-1``.
* :func:`avg_active_signals` - AFML 10.2: at every event time average the signals of the bets
  still open, so overlapping bets do not stack.
* :func:`discretize_signal` - round to a step ``d`` to damp turnover (``round(m / d) * d``).
* :func:`bet_size_sigmoid` / :func:`bet_size_power` and their inverses
  (:func:`inverse_price_sigmoid`, :func:`inverse_price_power`), :func:`calibrate_sigmoid_width`,
  :func:`target_position`, :func:`limit_price` - dynamic sizing from a price forecast ``f`` and
  the market price ``p`` (AFML 10.4): the size grows with the divergence ``x = f - p``.
* :func:`apply_budget` - clip per-name size, then cap gross and net exposure.
* :func:`size_to_quantity` - fraction of equity to a whole number of lots.

Floats only; sizes are fractions of the maximum position in ``[-1, 1]``.  Stdlib only.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import overload

from vietquant.stats.distributions import normal_cdf
from vietquant.tables import Table


def bet_size_probability(prob: float, side: float = 1.0, n_classes: int = 2) -> float:
    """Size in ``[-1, 1]`` of a bet on the predicted class with probability ``prob``.

    ``side`` is the direction (+1/-1, or the primary model's side for meta-labelling; for a
    plain binary classifier pass ``+1`` for class "up" and ``-1`` for class "down").  For a
    probability below ``1/n_classes`` the size is negative of the nominal side (the model is
    worse than chance) rather than an error.
    """
    if isinstance(n_classes, bool) or not isinstance(n_classes, int) or n_classes < 2:
        raise ValueError("n_classes must be an integer >= 2")
    if isinstance(prob, bool) or not 0.0 <= prob <= 1.0 or math.isnan(prob):
        raise ValueError("prob must be in [0, 1]")
    if prob == 1.0:
        return float(side)
    if prob == 0.0:
        return -float(side)
    z = (prob - 1.0 / n_classes) / math.sqrt(prob * (1.0 - prob))
    return float(side) * (2.0 * normal_cdf(z) - 1.0)


def bet_sizes_probability(
    probs: Sequence[float], sides: Sequence[float] | float = 1.0, n_classes: int = 2
) -> list[float]:
    """:func:`bet_size_probability` over a sequence (``sides`` scalar or per element)."""
    if isinstance(sides, int | float):
        sides = [float(sides)] * len(probs)
    if len(sides) != len(probs):
        raise ValueError("probs and sides must have the same length")
    return [bet_size_probability(p, s, n_classes) for p, s in zip(probs, sides, strict=True)]


def class_bet_size(
    probabilities: Mapping[object, float] | Sequence[float],
    classes: Sequence[object] | None = None,
) -> tuple[object, float]:
    """Multi-class size: ``(argmax class, size)`` from a probability vector.

    ``probabilities`` is a mapping ``{class: p}`` or a sequence aligned with ``classes``; the
    size is :func:`bet_size_probability` of the winning probability with ``K`` = number of
    classes, unsigned (the caller maps the class to a side).
    """
    if isinstance(probabilities, Mapping):
        labels, values = list(probabilities), [float(v) for v in probabilities.values()]
    else:
        values = [float(v) for v in probabilities]
        labels = list(classes) if classes is not None else list(range(len(values)))
        if len(labels) != len(values):
            raise ValueError("classes and probabilities differ in length")
    if len(values) < 2:
        raise ValueError("need at least two classes")
    if abs(math.fsum(values) - 1.0) > 1e-6:
        raise ValueError("probabilities must sum to 1")
    best = max(range(len(values)), key=values.__getitem__)
    return labels[best], bet_size_probability(values[best], 1.0, len(values))


def avg_active_signals(
    starts: Sequence[datetime | float],
    ends: Sequence[datetime | float | None],
    signals: Sequence[float],
) -> Table:
    """Average the signals of all bets open at each event time (AFML snippet 10.2).

    Bet ``i`` is open on ``starts[i] <= t < ends[i]`` (``None`` end = open forever).  The output
    has one row per distinct start or end time, ``ts`` ascending, ``signal`` = the mean of the
    open bets' signals (``0`` when none is open).  Each ``signal`` uses only bets that started at
    or before ``ts`` (causal given the ends are known by then).
    """
    n = len(starts)
    if len(ends) != n or len(signals) != n:
        raise ValueError("starts, ends and signals must have the same length")
    points = sorted({*starts, *(e for e in ends if e is not None)})  # type: ignore[type-var]
    if not points:
        return Table({"ts": [], "signal": []}, name="avg_active_signals")
    order = sorted(range(n), key=lambda i: starts[i])  # type: ignore[arg-type,return-value]
    sig = [float(s) for s in signals]
    active: dict[int, float] = {}
    pending_end = sorted(
        (i for i in range(n) if ends[i] is not None),
        key=lambda i: ends[i],  # type: ignore[arg-type,return-value]
    )
    out_signal: list[float] = []
    nxt_start = nxt_end = 0
    for t in points:
        while nxt_start < n and starts[order[nxt_start]] <= t:  # type: ignore[operator]
            active[order[nxt_start]] = sig[order[nxt_start]]
            nxt_start += 1
        while nxt_end < len(pending_end) and ends[pending_end[nxt_end]] <= t:  # type: ignore[operator]
            active.pop(pending_end[nxt_end], None)
            nxt_end += 1
        out_signal.append(math.fsum(active.values()) / len(active) if active else 0.0)
    return Table({"ts": points, "signal": out_signal}, name="avg_active_signals")


@overload
def discretize_signal(signal: float, step: float) -> float: ...
@overload
def discretize_signal(signal: Sequence[float], step: float) -> list[float]: ...
def discretize_signal(signal: float | Sequence[float], step: float) -> float | list[float]:
    """Round sizes to multiples of ``step`` in ``(0, 1]`` and clip to ``[-1, 1]`` (AFML 10.3)."""
    if not 0.0 < step <= 1.0:
        raise ValueError("step must be in (0, 1]")

    def one(m: float) -> float:
        return max(-1.0, min(1.0, round(m / step) * step))

    if isinstance(signal, int | float):
        return one(float(signal))
    return [one(float(m)) for m in signal]


def bet_size_sigmoid(x: float, w: float) -> float:
    """``m = x / sqrt(w + x^2)``: sigmoid size of the divergence ``x`` with width ``w > 0``."""
    if not w > 0:
        raise ValueError("w must be positive")
    return x / math.sqrt(w + x * x)


def bet_size_power(x: float, w: float) -> float:
    """``m = sign(x) |x|^w`` for a divergence ``x`` in ``[-1, 1]`` and exponent ``w >= 0``."""
    if not w >= 0:
        raise ValueError("w must be nonnegative")
    if not -1.0 <= x <= 1.0:
        raise ValueError("x must lie in [-1, 1] for the power function")
    return math.copysign(abs(x) ** w, x) if x else 0.0


def calibrate_sigmoid_width(x: float, m: float) -> float:
    """The width ``w`` for which a divergence ``x`` gives size ``m``: ``w = x^2 (m^-2 - 1)``."""
    if not 0.0 < abs(m) < 1.0 or x == 0:
        raise ValueError("need 0 < |m| < 1 and x != 0")
    return x * x * (1.0 / (m * m) - 1.0)


def inverse_price_sigmoid(forecast: float, w: float, m: float) -> float:
    """Price at which the sigmoid size equals ``m``: ``f - m sqrt(w / (1 - m^2))``."""
    if not -1.0 < m < 1.0:
        raise ValueError("m must be in (-1, 1)")
    return forecast - m * math.sqrt(w / (1.0 - m * m))


def inverse_price_power(forecast: float, w: float, m: float, max_divergence: float = 1.0) -> float:
    """Price at which the power size equals ``m``: ``f - sign(m) |m|^(1/w) * max_divergence``."""
    if not w > 0:
        raise ValueError("w must be positive for the inverse")
    if not -1.0 <= m <= 1.0:
        raise ValueError("m must be in [-1, 1]")
    return forecast - math.copysign(abs(m) ** (1.0 / w), m) * max_divergence


def _whole(x: float) -> int:
    """``floor(x)`` of a computed ``x >= 0``, counting a value within a relative ``1e-9`` below a
    whole number as that number: float rounding puts ``0.29 * 100`` and ``1/3 * 300`` just below
    29 and 100.  A value really below a boundary (relative ``1e-6``) still rounds down."""
    return math.floor(x + 1e-9 * max(1.0, x))


def target_position(size: float, max_position: int) -> int:
    """Whole-unit position ``size * max_position`` truncated toward zero (``0.29`` of 100 units
    is 29 and ``1/3`` of 300 is 100, despite float rounding; see ``_whole``)."""
    if isinstance(max_position, bool) or not isinstance(max_position, int) or max_position < 0:
        raise ValueError("max_position must be a nonnegative integer")
    if not -1.0 <= size <= 1.0:
        raise ValueError("size must be in [-1, 1]")
    units = _whole(abs(size) * max_position)
    return -units if size < 0 else units


def limit_price(target: int, position: int, forecast: float, w: float, max_position: int) -> float:
    """Average limit price for moving from ``position`` to ``target`` units (AFML 10.4).

    Each unit traded (positions ``position + 1 .. target``, or ``position - 1 .. target`` when
    selling) is priced where the sigmoid size equals ``unit / max_position`` and the result is
    their mean, so the order is worked at the price the model is willing to pay.  A unit at
    ``|size| = 1`` has an unbounded price and is priced at the previous step.
    """
    if target == position:
        raise ValueError("target equals position: no order")
    if max_position < 1 or abs(target) > max_position or abs(position) > max_position:
        raise ValueError("positions must lie within +/- max_position")
    sgn = 1 if target > position else -1
    total, count = 0.0, 0
    for unit in range(position + sgn, target + sgn, sgn):
        m = unit / max_position
        if abs(m) >= 1.0:  # the price of a full position is unbounded: use the previous step
            m = math.copysign((max_position - 1) / max_position, m)
        total += inverse_price_sigmoid(forecast, w, m)
        count += 1
    return total / count


def apply_budget(
    sizes: Mapping[str, float] | Sequence[float],
    *,
    per_position: float = 1.0,
    max_gross: float | None = None,
    max_net: float | None = None,
) -> dict[str, float] | list[float]:
    """Clip every size to ``+/-per_position``, then scale to the gross and net budgets.

    Order: (1) clip each ``|s| <= per_position``; (2) if ``sum |s| > max_gross`` multiply all by
    ``max_gross / sum |s|``; (3) if ``|sum s| > max_net`` scale only the dominant side (longs if
    net is long) so the net equals ``max_net`` exactly.  Steps (2) and (3) only shrink, so every
    budget holds on exit.  Returns the same container type as the input.
    """
    if not per_position > 0:
        raise ValueError("per_position must be positive")
    for name, v in (("max_gross", max_gross), ("max_net", max_net)):
        if v is not None and not v >= 0:
            raise ValueError(f"{name} must be nonnegative")
    keys = list(sizes) if isinstance(sizes, Mapping) else None
    values = [float(sizes[k]) for k in keys] if keys is not None else [float(s) for s in sizes]  # type: ignore[index]
    if any(math.isnan(v) for v in values):
        raise ValueError("sizes must not contain nan")
    values = [max(-per_position, min(per_position, v)) for v in values]
    if max_gross is not None:
        gross = math.fsum(abs(v) for v in values)
        if gross > max_gross:
            factor = max_gross / gross
            values = [v * factor for v in values]
    if max_net is not None:
        net = math.fsum(values)
        if abs(net) > max_net:
            longs = math.fsum(v for v in values if v > 0)
            shorts = -math.fsum(v for v in values if v < 0)
            if net > 0:
                factor = (shorts + max_net) / longs
                values = [v * factor if v > 0 else v for v in values]
            else:
                factor = (longs + max_net) / shorts
                values = [v * factor if v < 0 else v for v in values]
    return dict(zip(keys, values, strict=True)) if keys is not None else values


def size_to_quantity(size: float, equity: float, price: float, lot_size: int = 1) -> int:
    """Whole shares for ``size`` (fraction of ``equity``) at ``price``, truncated to lots.

    ``size * equity / price`` rounded toward zero to a multiple of ``lot_size`` (VN equities
    trade in lots of 100 on HOSE since 2021).  Sign follows ``size``.  Float rounding just below
    a whole lot does not lose it: 29% of 100,000,000 at 10,000 is 2,900 shares and 1/3 of
    300,000,000 at 10,000 is 10,000 (see ``_whole``).
    """
    if not (price > 0 and equity >= 0):
        raise ValueError("price must be positive and equity nonnegative")
    if isinstance(lot_size, bool) or not isinstance(lot_size, int) or lot_size < 1:
        raise ValueError("lot_size must be a positive integer")
    shares = _whole(abs(size) * equity / price / lot_size) * lot_size
    return -shares if size < 0 else shares
