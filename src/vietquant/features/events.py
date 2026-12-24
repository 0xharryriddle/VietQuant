"""Event sampling for labels: the symmetric CUSUM filter and daily volatility (AFML ch. 2-3).

* :func:`cusum_events` - López de Prado's symmetric CUSUM filter (snippet 2.4): sample a bar
  only when the cumulated up or down move since the last event exceeds a threshold, so quiet
  stretches are not over-sampled.  Fixed threshold or one per bar (for example a volatility
  estimate, which makes the filter adaptive).
* :func:`daily_vol` - exponentially weighted standard deviation of returns over a one-day (or
  ``n``-bar) look-back (snippet 3.1), the usual target for :func:`vietquant.features.labels
  .triple_barrier`.

Both are causal: the value at bar ``t`` uses data up to ``t`` only.  Stdlib only, float.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Sequence
from datetime import datetime, timedelta

from vietquant.stats._validate import finite_series

_NAN = float("nan")


def cusum_events(
    values: Sequence[float],
    threshold: float | Sequence[float],
    *,
    log: bool = False,
) -> list[int]:
    """Indices of the bars at which the symmetric CUSUM filter fires.

    ``values`` are levels (prices or log-prices); the filter accumulates the first differences
    (``log=True``: log returns of positive prices).  With ``S+_t = max(0, S+_{t-1} + d_t)`` and
    ``S-_t = min(0, S-_{t-1} + d_t)``, bar ``t`` is an event when ``S-_t < -h_t`` (then ``S-`` is
    reset to 0) or ``S+_t > h_t`` (then ``S+`` is reset).  ``h`` is a positive scalar, or a
    sequence with one positive value per bar (``h[t]`` applies to the move into bar ``t``;
    ``h[0]`` is unused).  Bar 0 can never be an event.
    """
    series = finite_series(values, "values", minimum=2)
    n = len(series)
    if isinstance(threshold, bool):
        raise ValueError("threshold must be a positive number or one per bar, not a bool")
    if isinstance(threshold, int | float):
        h = [float(threshold)] * n
    else:
        h = [float(v) for v in threshold]
        if len(h) != n:
            raise ValueError("threshold sequence must have one value per bar")
    if any(not (math.isfinite(v) and v > 0) for v in h[1:]):
        raise ValueError("thresholds must be positive and finite")
    if log and any(v <= 0 for v in series):
        raise ValueError("log=True needs positive values")
    pos = neg = 0.0
    events: list[int] = []
    for t in range(1, n):
        diff = math.log(series[t] / series[t - 1]) if log else series[t] - series[t - 1]
        pos = max(0.0, pos + diff)
        neg = min(0.0, neg + diff)
        if neg < -h[t]:
            neg = 0.0
            events.append(t)
        elif pos > h[t]:
            pos = 0.0
            events.append(t)
    return events


def ewm_std(values: Sequence[float], span: int) -> list[float]:
    """Exponentially weighted standard deviation (``adjust=True``, unbiased, like pandas).

    ``alpha = 2/(span+1)``; weights ``(1-alpha)^age``.  Entries ``nan`` in ``values`` are
    skipped as missing observations (they keep the decay clock running, as pandas does) and the
    output is ``nan`` until two observations exist.  Causal and O(n).
    """
    if isinstance(span, bool) or not isinstance(span, int) or span < 1:
        raise ValueError("span must be a positive integer")
    alpha = 2.0 / (span + 1.0)
    decay = 1.0 - alpha
    # West's (1979) weighted update of the mean and the sum of squared deviations ``m2``: no
    # difference of large raw sums, so a large level or an outlier does not leave a residual.
    s_w = s_w2 = mean = m2 = 0.0
    out: list[float] = []
    for v in values:
        s_w *= decay
        s_w2 *= decay * decay
        m2 *= decay
        if not math.isnan(v):
            s_w += 1.0
            s_w2 += 1.0
            delta = v - mean
            mean += delta / s_w
            m2 += delta * (v - mean)
        denom = s_w * s_w - s_w2
        if s_w <= 0 or denom <= 1e-15 * s_w * s_w:
            out.append(_NAN)
            continue
        out.append(math.sqrt(max(m2 * s_w / denom, 0.0)))
    return out


def daily_vol(
    close: Sequence[float],
    ts: Sequence[datetime] | None = None,
    span: int = 100,
    *,
    days: int = 1,
) -> list[float]:
    """EWM standard deviation of ``days``-day (or ``days``-bar) returns (AFML snippet 3.1).

    Without ``ts`` the return at bar ``t`` is ``close[t]/close[t-days] - 1``.  With ``ts`` it is
    ``close[t] / close[j] - 1`` where ``j`` is the last bar at or before ``ts[t] - days`` calendar
    days (intraday bars therefore get a true 1-day return); bars with no such ``j`` have no
    return.  The result has one entry per bar, ``nan`` where the volatility is not yet defined.
    Strictly causal.
    """
    prices = finite_series(close, "close", minimum=2)
    if any(p <= 0 for p in prices):
        raise ValueError("close must be positive")
    if isinstance(days, bool) or not isinstance(days, int) or days < 1:
        raise ValueError("days must be a positive integer")
    n = len(prices)
    rets = [_NAN] * n
    if ts is None:
        for t in range(days, n):
            rets[t] = prices[t] / prices[t - days] - 1.0
    else:
        if len(ts) != n:
            raise ValueError("ts and close must have the same length")
        stamps = list(ts)
        if any(b < a for a, b in zip(stamps, stamps[1:], strict=False)):
            raise ValueError("ts must be sorted")
        for t in range(n):
            j = bisect_right(stamps, stamps[t] - timedelta(days=days)) - 1
            if j >= 0:
                rets[t] = prices[t] / prices[j] - 1.0
    return ewm_std(rets, span)
