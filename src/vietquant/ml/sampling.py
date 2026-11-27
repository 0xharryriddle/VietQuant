"""Overlapping-label sampling and weights (López de Prado, *Advances in Financial ML*, ch. 4).

Labels whose windows overlap are not independent: a training set of them is smaller than it
looks and over-weights busy periods.  This module quantifies the overlap on the bar timeline and
corrects for it.  A label window is the *inclusive* bar range ``[start, end]`` (a
:class:`vietquant.ml.cv.SampleWindows`, as :func:`vietquant.ml.cv.sample_windows` builds from a
``label_end`` column, or :func:`windows_on_bars` from the ``ts`` / ``t1`` columns of a label
table on the real bar timeline).

* :func:`concurrency` - how many labels are alive at each bar (``c_t``).
* :func:`average_uniqueness` - ``u_i = mean_{t in window i} 1 / c_t`` (``1`` for a label no
  other label touches).
* :func:`sequential_bootstrap` - bootstrap that draws the next sample with probability
  proportional to the average uniqueness it would have given the samples already drawn
  (AFML 4.5); seeded.
* :func:`sample_weights` - return-attribution weights (``|sum_t r_t / c_t|`` scaled to sum to
  ``N``), uniqueness weights, and the linear time-decay factor of AFML 4.11.

Stdlib only; O(sum of window lengths) except the bootstrap, which updates only the windows that
share a bar with the sample just drawn.
"""

from __future__ import annotations

import math
import random
from bisect import bisect_left
from collections.abc import Sequence
from datetime import datetime
from typing import Literal

from vietquant.ml.cv import SampleWindows
from vietquant.stats._validate import finite_series


def windows_on_bars(
    bar_ts: Sequence[datetime], t0: Sequence[datetime], t1: Sequence[datetime]
) -> SampleWindows:
    """Windows ``[t0, t1]`` located on the bar timeline ``bar_ts``.

    ``t0`` / ``t1`` are the ``ts`` and ``t1`` (``label_end``) columns of a label table.  Every
    ``t0`` / ``t1`` must be a bar timestamp, so a label can never end before it starts or lie
    off the timeline.
    """
    stamps = tuple(bar_ts)
    if any(b <= a for a, b in zip(stamps, stamps[1:], strict=False)):
        raise ValueError("bar_ts must be strictly increasing")
    if len(t0) != len(t1):
        raise ValueError("t0 and t1 must have the same length")
    start, end = [], []
    for a, b in zip(t0, t1, strict=True):
        i, j = bisect_left(stamps, a), bisect_left(stamps, b)
        if i >= len(stamps) or stamps[i] != a or j >= len(stamps) or stamps[j] != b:
            raise ValueError("t0 and t1 must be bar timestamps")
        if j < i:
            raise ValueError("t1 precedes t0")
        start.append(i)
        end.append(j)
    return SampleWindows(stamps, tuple(start), tuple(end))


def _check(windows: SampleWindows) -> tuple[int, int]:
    n_bars, n = len(windows.stamps), len(windows.start)
    if len(windows.end) != n:
        raise ValueError("windows start and end differ in length")
    for s, e in zip(windows.start, windows.end, strict=True):
        if not 0 <= s <= e < n_bars:
            raise ValueError(f"window [{s}, {e}] lies outside the {n_bars}-bar timeline")
    return n_bars, n


def concurrency(windows: SampleWindows) -> list[int]:
    """Number of labels whose window contains each bar of the timeline."""
    n_bars, _ = _check(windows)
    delta = [0] * (n_bars + 1)
    for s, e in zip(windows.start, windows.end, strict=True):
        delta[s] += 1
        delta[e + 1] -= 1
    out, running = [], 0
    for t in range(n_bars):
        running += delta[t]
        out.append(running)
    return out


def average_uniqueness(windows: SampleWindows) -> list[float]:
    """``u_i = mean over window i of 1/c_t`` for every label (in ``(0, 1]``)."""
    c = concurrency(windows)
    prefix = [0.0]
    for v in c:
        prefix.append(prefix[-1] + (1.0 / v if v else 0.0))
    return [
        (prefix[e + 1] - prefix[s]) / (e - s + 1)
        for s, e in zip(windows.start, windows.end, strict=True)
    ]


def sequential_bootstrap_probabilities(
    windows: SampleWindows, drawn: Sequence[int] = ()
) -> list[float]:
    """Draw probabilities for the next sample given the indices already ``drawn``.

    Brute force (the definition, O(N * L)): candidate ``j`` gets
    ``mean_{t in window j} 1 / (1 + c_t)`` with ``c_t`` the concurrency among ``drawn``;
    probabilities are those values normalised to sum to one.
    """
    n_bars, n = _check(windows)
    c = [0] * n_bars
    for i in drawn:
        if not 0 <= i < n:
            raise ValueError(f"drawn index {i} out of range")
        for t in range(windows.start[i], windows.end[i] + 1):
            c[t] += 1
    u = [
        math.fsum(1.0 / (1 + c[t]) for t in range(s, e + 1)) / (e - s + 1)
        for s, e in zip(windows.start, windows.end, strict=True)
    ]
    total = math.fsum(u)
    return [v / total for v in u]


def sequential_bootstrap(windows: SampleWindows, n: int | None = None, *, seed: int) -> list[int]:
    """Sequential bootstrap draw of ``n`` label indices (default: as many as there are labels).

    Each draw picks index ``j`` with probability proportional to the average uniqueness its
    window would have in the sample drawn so far (see
    :func:`sequential_bootstrap_probabilities`, the brute-force definition).  With ``r =
    Random(seed).random()`` per draw the chosen index is the first whose cumulative probability
    exceeds ``r``.  Samples are drawn with replacement; ``seed`` is required.  The result's
    average uniqueness is higher than that of an ordinary bootstrap of the same size.
    """
    n_bars, count = _check(windows)
    if count == 0:
        raise ValueError("there are no labels to sample")
    draws = count if n is None else n
    if isinstance(draws, bool) or not isinstance(draws, int) or draws < 1:
        raise ValueError("n must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    rng = random.Random(seed)
    start, end = windows.start, windows.end
    cover: list[list[int]] = [[] for _ in range(n_bars)]
    for i in range(count):
        for t in range(start[i], end[i] + 1):
            cover[t].append(i)
    conc = [0] * n_bars
    # u[j] = mean_{t in window j} 1/(1 + conc[t]); a Fenwick tree over u gives O(log N) draws.
    u = [1.0] * count
    tree = [0.0] * (count + 1)
    for i in range(1, count + 1):
        tree[i] += 1.0
        j = i + (i & -i)
        if j <= count:
            tree[j] += tree[i]
    top = 1 << (count.bit_length() - 1)
    out: list[int] = []
    for _ in range(draws):
        total, pos, step = 0.0, 0, top
        while step:  # total mass = prefix(count)
            if pos + step <= count:
                total += tree[pos + step]
                pos += step
            step >>= 1
        r = rng.random() * total
        pos, step = 0, top
        while step:
            nxt = pos + step
            if nxt <= count and tree[nxt] <= r:
                pos = nxt
                r -= tree[nxt]
            step >>= 1
        pick = min(pos, count - 1)
        out.append(pick)
        affected: set[int] = set()
        for t in range(start[pick], end[pick] + 1):
            conc[t] += 1
            affected.update(cover[t])
        for j in affected:
            s, e = start[j], end[j]
            new = math.fsum(1.0 / (1 + conc[t]) for t in range(s, e + 1)) / (e - s + 1)
            delta = new - u[j]
            u[j] = new
            k = j + 1
            while k <= count:
                tree[k] += delta
                k += k & -k
    return out


def time_decay_factors(windows: SampleWindows, decay: float = 1.0) -> list[float]:
    """AFML 4.11 linear time-decay factor per label (``1`` = newest, ``decay`` = oldest).

    Labels are ordered by ``(start, end)``; the abscissa is the cumulative average uniqueness
    (so redundant labels age less than unique ones).  ``decay = 1`` gives no decay; ``0 <= decay
    < 1`` decays linearly to ``decay`` for the oldest label; ``decay < 0`` gives the oldest
    ``-decay`` share of the cumulative uniqueness a zero weight.  ``decay`` must be ``>= -1``.
    """
    if isinstance(decay, bool) or not isinstance(decay, int | float) or not -1.0 <= decay <= 1.0:
        raise ValueError("decay must be a number in [-1, 1]")
    _check(windows)
    uniq = average_uniqueness(windows)
    order = sorted(range(len(uniq)), key=lambda i: (windows.start[i], windows.end[i], i))
    cum, acc = [], 0.0
    for i in order:
        acc += uniq[i]
        cum.append(acc)
    last = cum[-1]
    slope = (1.0 - decay) / last if decay >= 0 else 1.0 / ((decay + 1.0) * last)
    const = 1.0 - slope * last
    factors = [0.0] * len(uniq)
    for rank, i in enumerate(order):
        factors[i] = max(0.0, const + slope * cum[rank])
    return factors


def sample_weights(
    windows: SampleWindows,
    returns: Sequence[float] | None = None,
    *,
    scheme: Literal["return", "uniqueness"] = "return",
    decay: float | None = None,
) -> list[float]:
    """Training weights for overlapping labels.

    ``scheme="return"`` (AFML 4.10): ``w_i = |sum_{t in window i} r_t / c_t|`` where ``returns``
    are the per-bar (log) returns on the same timeline (one per bar), scaled so the weights sum
    to the number of labels.  ``scheme="uniqueness"``: ``w_i = u_i`` scaled the same way.  With
    ``decay`` set, the weights are multiplied by :func:`time_decay_factors` (not rescaled, as in
    AFML).  The weights of a label set whose windows never overlap are all equal under
    ``"uniqueness"``.
    """
    n_bars, n = _check(windows)
    if scheme == "uniqueness":
        base = average_uniqueness(windows)
    elif scheme == "return":
        if returns is None:
            raise ValueError("returns are required for scheme='return'")
        r = finite_series(returns, "returns")
        if len(r) != n_bars:
            raise ValueError(f"returns must have one value per bar ({n_bars})")
        c = concurrency(windows)
        prefix = [0.0]
        for rt, ct in zip(r, c, strict=True):
            prefix.append(prefix[-1] + (rt / ct if ct else 0.0))
        base = [
            abs(prefix[e + 1] - prefix[s]) for s, e in zip(windows.start, windows.end, strict=True)
        ]
    else:
        raise ValueError("scheme must be 'return' or 'uniqueness'")
    total = math.fsum(base)
    if not total > 0:
        raise ValueError("weights sum to zero (all attributed returns are zero)")
    weights = [w * n / total for w in base]
    if decay is not None:
        factors = time_decay_factors(windows, decay)
        weights = [w * f for w, f in zip(weights, factors, strict=True)]
    return weights
