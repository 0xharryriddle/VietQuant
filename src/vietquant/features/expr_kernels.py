"""Standard-library kernels of the expression engine (:mod:`vietquant.features.expr`).

Every function works on plain ``list[float]`` and follows the operator semantics of Qlib's
``qlib.data.ops`` as pandas evaluates them with ``min_periods=1``:

* a rolling window ending at bar ``i`` is ``x[max(0, i - w + 1) : i + 1]`` (``w == 0`` is the
  expanding window ``x[: i + 1]``); NaN and ``+-inf`` are *missing* and skipped; a window with no
  finite value yields NaN;
* ``Std`` / ``Var`` / ``Cov`` / ``Corr`` use ``ddof = 1`` and are NaN below two observations,
  ``Skew`` / ``Kurt`` are the bias-corrected sample statistics (NaN below 3 / 4 observations or
  for a constant window);
* ``Rank`` is the average-tie percentile ``rank / n`` of the current value in its window;
* ``Slope`` / ``Resi`` / ``Rsquare`` regress the finite values on their positions in the window
  (a missing value keeps its slot, as in Qlib's ``rolling.pyx``); ``Rsquare`` and ``Corr`` are
  NaN where a rolling input std is ``<= 2e-5``;
* division follows IEEE (``x / 0`` is ``+-inf`` or NaN), ``Log`` of a negative is NaN.

The NumPy twin in :mod:`vietquant.features.expr_numpy` must return the same numbers.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

NAN = math.nan
INF = math.inf
STD_ATOL = 2e-5  # Qlib's np.isclose(std, 0, atol=2e-5) guard for Rsquare / Corr

Floats = list[float]


# ------------------------------------------------------------------ elementwise (IEEE)
def div(a: float, b: float) -> float:
    try:
        return a / b
    except ZeroDivisionError:
        if a != a or a == 0:
            return NAN
        return INF if (a > 0) == (math.copysign(1.0, b) > 0) else -INF


def power(a: float, b: float) -> float:
    try:
        r = a**b
    except ZeroDivisionError:
        return INF
    except OverflowError:
        odd = b == int(b) and int(b) % 2 == 1
        return -INF if (a < 0 and odd) else INF
    return NAN if isinstance(r, complex) else r


def log(x: float) -> float:
    if x != x or x < 0:
        return NAN
    return -INF if x == 0 else math.log(x)


def sign(x: float) -> float:
    if x != x:
        return NAN
    return float((x > 0) - (x < 0))


def greater(a: float, b: float) -> float:
    """``np.maximum``: NaN propagates."""
    if a != a or b != b:
        return NAN
    return a if a >= b else b


def less(a: float, b: float) -> float:
    """``np.minimum``: NaN propagates."""
    if a != a or b != b:
        return NAN
    return a if a <= b else b


def truth(x: float) -> bool:
    """Condition semantics: NaN and 0 are false."""
    return x == x and x != 0.0


SCALAR1: dict[str, Callable[[float], float]] = {
    "Neg": lambda a: -a,
    "Abs": abs,
    "Sign": sign,
    "Log": log,
    "Not": lambda a: 0.0 if truth(a) else 1.0,
}
SCALAR2: dict[str, Callable[[float, float], float]] = {
    "Add": lambda a, b: a + b,
    "Sub": lambda a, b: a - b,
    "Mul": lambda a, b: a * b,
    "Div": div,
    "Power": power,
    "Greater": greater,
    "Less": less,
    "Gt": lambda a, b: float(a > b),
    "Ge": lambda a, b: float(a >= b),
    "Lt": lambda a, b: float(a < b),
    "Le": lambda a, b: float(a <= b),
    "Eq": lambda a, b: float(a == b),
    "Ne": lambda a, b: float(a != b),
    "And": lambda a, b: float(truth(a) and truth(b)),
    "Or": lambda a, b: float(truth(a) or truth(b)),
    "Mask": lambda a, c: a if truth(c) else NAN,
}


def if_(c: float, a: float, b: float) -> float:
    return a if truth(c) else b


# ------------------------------------------------------------------ shifts
def ref(x: Floats, k: int) -> Floats:
    """``Ref(x, k)``: ``x`` shifted ``k`` bars into the past (``k < 0``: the future)."""
    n = len(x)
    if k == 0:
        return list(x)
    if k > 0:
        return [NAN] * min(k, n) + x[: max(n - k, 0)]
    return x[-k:] + [NAN] * min(-k, n)


# ------------------------------------------------------------------ rolling drivers
def roll(x: Sequence[float], w: int, fn: Callable[[Floats], float]) -> Floats:
    """Apply ``fn`` to the finite values of every window (NaN when the window has none)."""
    out: Floats = []
    isfinite = math.isfinite
    for i in range(len(x)):
        lo = max(0, i - w + 1) if w else 0
        vals = [v for v in x[lo : i + 1] if isfinite(v)]
        out.append(fn(vals) if vals else NAN)
    return out


def roll_raw(x: Sequence[float], w: int, fn: Callable[[Floats], float]) -> Floats:
    """Apply ``fn`` to every raw window (the kernel handles missing values itself)."""
    out: Floats = []
    for i in range(len(x)):
        lo = max(0, i - w + 1) if w else 0
        out.append(fn(list(x[lo : i + 1])))
    return out


def roll_pair(
    x: Sequence[float], y: Sequence[float], w: int, fn: Callable[[Floats, Floats], float]
) -> Floats:
    """Apply ``fn`` to the pairwise-complete (both finite) values of every window pair."""
    out: Floats = []
    isfinite = math.isfinite
    for i in range(len(x)):
        lo = max(0, i - w + 1) if w else 0
        xs: Floats = []
        ys: Floats = []
        for a, b in zip(x[lo : i + 1], y[lo : i + 1], strict=True):
            if isfinite(a) and isfinite(b):
                xs.append(a)
                ys.append(b)
        out.append(fn(xs, ys) if xs else NAN)
    return out


# ------------------------------------------------------------------ finite-window kernels
def k_sum(v: Floats) -> float:
    return math.fsum(v)


def k_mean(v: Floats) -> float:
    return math.fsum(v) / len(v)


def k_var(v: Floats) -> float:
    n = len(v)
    if n < 2:
        return NAN
    m = math.fsum(v) / n
    return math.fsum((t - m) ** 2 for t in v) / (n - 1)


def k_std(v: Floats) -> float:
    var = k_var(v)
    return var if var != var else math.sqrt(var)


def k_skew(v: Floats) -> float:
    n = len(v)
    if n < 3 or max(v) == min(v):
        return NAN
    m = math.fsum(v) / n
    d = [t - m for t in v]
    m2 = math.fsum(t * t for t in d) / n
    m3 = math.fsum(t * t * t for t in d) / n
    return math.sqrt(n * (n - 1)) / (n - 2) * m3 / m2**1.5


def k_kurt(v: Floats) -> float:
    n = len(v)
    if n < 4 or max(v) == min(v):
        return NAN
    m = math.fsum(v) / n
    d = [t - m for t in v]
    m2 = math.fsum(t * t for t in d) / n
    m4 = math.fsum((t * t) ** 2 for t in d) / n
    g2 = m4 / (m2 * m2) - 3.0
    return (n - 1) / ((n - 2) * (n - 3)) * ((n + 1) * g2 + 6.0)


def k_max(v: Floats) -> float:
    return max(v)


def k_min(v: Floats) -> float:
    return min(v)


def k_count(v: Floats) -> float:
    return float(len(v))


def k_mad(v: Floats) -> float:
    m = math.fsum(v) / len(v)
    return math.fsum(abs(t - m) for t in v) / len(v)


def k_quantile(q: float) -> Callable[[Floats], float]:
    def fn(v: Floats) -> float:
        s = sorted(v)
        pos = q * (len(s) - 1)
        lo = int(pos)
        frac = pos - lo
        if frac == 0:
            return s[lo]
        return s[lo] + (s[lo + 1] - s[lo]) * frac

    return fn


def k_wma(v: Floats) -> float:
    """Linearly weighted mean: weights ``1 .. n`` (the newest value weighs most)."""
    n = len(v)
    return math.fsum((j + 1) * t for j, t in enumerate(v)) / (n * (n + 1) / 2)


# ------------------------------------------------------------------ raw-window kernels
def _regression(w: Floats) -> tuple[int, float, float, float, float, float]:
    """``(n, mean x, mean y, Sxx, Sxy, Syy)`` of the finite values of the raw window ``w``
    regressed on their positions in it, so a missing value keeps its slot (Qlib's
    ``rolling.pyx``).  A window without a missing value takes the closed form on ``0 .. n - 1``,
    which gives the same numbers."""
    if all(map(math.isfinite, w)):
        n = len(w)
        if n < 2:
            return n, NAN, NAN, NAN, NAN, NAN
        xm = (n - 1) / 2
        ym = math.fsum(w) / n
        sxy = math.fsum((j - xm) * (t - ym) for j, t in enumerate(w))
        syy = math.fsum((t - ym) ** 2 for t in w)
        return n, xm, ym, n * (n * n - 1) / 12, sxy, syy
    pts = [(j, t) for j, t in enumerate(w) if math.isfinite(t)]
    n = len(pts)
    if n < 2:
        return n, NAN, NAN, NAN, NAN, NAN
    xm = math.fsum(j for j, _ in pts) / n
    ym = math.fsum(t for _, t in pts) / n
    sxx = math.fsum((j - xm) ** 2 for j, _ in pts)
    sxy = math.fsum((j - xm) * (t - ym) for j, t in pts)
    syy = math.fsum((t - ym) ** 2 for _, t in pts)
    return n, xm, ym, sxx, sxy, syy


def k_slope(w: Floats) -> float:
    n, _, _, sxx, sxy, _ = _regression(w)
    return sxy / sxx if n >= 2 else NAN


def k_rsquare(w: Floats) -> float:
    n, _, _, sxx, sxy, syy = _regression(w)
    return div(sxy * sxy, sxx * syy) if n >= 2 else NAN


def k_idxmax(w: Floats) -> float:
    best, pos = -INF, -1
    for j, t in enumerate(w):
        if math.isfinite(t) and (pos < 0 or t > best):
            best, pos = t, j
    return NAN if pos < 0 else float(pos + 1)


def k_idxmin(w: Floats) -> float:
    best, pos = INF, -1
    for j, t in enumerate(w):
        if math.isfinite(t) and (pos < 0 or t < best):
            best, pos = t, j
    return NAN if pos < 0 else float(pos + 1)


def k_rank(w: Floats) -> float:
    cur = w[-1]
    if not math.isfinite(cur):
        return NAN
    vals = [t for t in w if math.isfinite(t)]
    less_n = sum(1 for t in vals if t < cur)
    equal = sum(1 for t in vals if t == cur)
    return (less_n + (equal + 1) / 2) / len(vals)


def k_resi(w: Floats) -> float:
    cur = w[-1]
    n, xm, ym, sxx, sxy, _ = _regression(w)
    if not math.isfinite(cur) or n < 2:
        return NAN
    return cur - (ym + sxy / sxx * (len(w) - 1 - xm))


# ------------------------------------------------------------------ pair kernels
def _pair_sums(xs: Floats, ys: Floats) -> tuple[int, float, float, float]:
    n = len(xs)
    mx = math.fsum(xs) / n
    my = math.fsum(ys) / n
    sxy = math.fsum((a - mx) * (b - my) for a, b in zip(xs, ys, strict=True))
    sxx = math.fsum((a - mx) ** 2 for a in xs)
    syy = math.fsum((b - my) ** 2 for b in ys)
    return n, sxy, sxx, syy


def k_corr(xs: Floats, ys: Floats) -> float:
    if len(xs) < 2:
        return NAN
    _, sxy, sxx, syy = _pair_sums(xs, ys)
    return div(sxy, math.sqrt(sxx * syy))


def k_cov(xs: Floats, ys: Floats) -> float:
    if len(xs) < 2:
        return NAN
    n, sxy, _, _ = _pair_sums(xs, ys)
    return sxy / (n - 1)


def flat_guard(result: Floats, inputs: Sequence[Sequence[float]], w: int) -> Floats:
    """NaN where any input's rolling std is within ``2e-5`` of 0 (NaN std: comparison is false)."""
    stds = [roll(x, w, k_std) for x in inputs]
    return [NAN if any(abs(s[i]) <= STD_ATOL for s in stds) else r for i, r in enumerate(result)]


# ------------------------------------------------------------------ exponential mean
def ema(x: Sequence[float], n: float) -> Floats:
    """Qlib ``EMA``: pandas ``ewm(span=n, adjust=True, min_periods=1)``.

    ``n == 0`` is the expanding Qlib variant (weights ``a ** age`` with ``a = 1 - 2 / (1 + len)``
    recomputed for each prefix); ``0 < n < 1`` is ``ewm(alpha=n)``.  Missing values keep their
    time slot (older weights decay across them, ``ignore_na=False``) and the average carries over.
    """
    out: Floats = []
    if n == 0:
        for i in range(len(x)):
            v = [t for t in x[: i + 1] if math.isfinite(t)]
            if not v:
                out.append(NAN)
                continue
            m = i + 1
            a = 1 - 2 / (1 + m)
            weights = [a ** (m - 1 - j) for j in range(m)]
            num = den = 0.0
            for t, wt in zip(x[: i + 1], weights, strict=True):
                if math.isfinite(t):
                    num += wt * t
                    den += wt
            out.append(num / den)
        return out
    alpha = n if n < 1 else 2.0 / (n + 1.0)
    decay = 1.0 - alpha
    num = den = 0.0
    for t in x:
        num *= decay
        den *= decay
        if math.isfinite(t):
            num += t
            den += 1.0
        out.append(num / den if den > 0.0 else NAN)
    return out


# ------------------------------------------------------------------ cross-sectional rows
def finite_positions(vals: Sequence[float]) -> list[int]:
    return [i for i, v in enumerate(vals) if math.isfinite(v)]


def average_ranks_of(values: Sequence[float]) -> list[float]:
    """1-based ascending ranks, ties share their mean rank."""
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        mean_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = mean_rank
        i = j + 1
    return ranks


def cs_rank(vals: Floats) -> Floats:
    """Percentile ``rank / n`` in ``(0, 1]`` over the finite values; others stay NaN."""
    pos = finite_positions(vals)
    out = [NAN] * len(vals)
    if pos:
        n = len(pos)
        for p, r in zip(pos, average_ranks_of([vals[p] for p in pos]), strict=True):
            out[p] = r / n
    return out


def cs_rank_desc(vals: Floats) -> Floats:
    """Rank with 1 = the largest value (ties share their mean rank); others stay NaN."""
    pos = finite_positions(vals)
    out = [NAN] * len(vals)
    if pos:
        for p, r in zip(pos, average_ranks_of([-vals[p] for p in pos]), strict=True):
            out[p] = r
    return out


def cs_demean(vals: Floats) -> Floats:
    pos = finite_positions(vals)
    out = [NAN] * len(vals)
    if pos:
        m = math.fsum(vals[p] for p in pos) / len(pos)
        for p in pos:
            out[p] = vals[p] - m
    return out


def cs_zscore(vals: Floats) -> Floats:
    """``(x - mean) / std`` with ``ddof = 1`` over the finite values (Qlib ``CSZScoreNorm``)."""
    pos = finite_positions(vals)
    out = [NAN] * len(vals)
    if len(pos) < 2:
        return out
    sub = [vals[p] for p in pos]
    m = math.fsum(sub) / len(sub)
    sd = math.sqrt(math.fsum((t - m) ** 2 for t in sub) / (len(sub) - 1))
    for p, t in zip(pos, sub, strict=True):
        out[p] = div(t - m, sd)
    return out


CS_ROW: dict[str, Callable[[Floats], Floats]] = {
    "CSRank": cs_rank,
    "CSRankDesc": cs_rank_desc,
    "CSDemean": cs_demean,
    "CSNeutralize": cs_demean,
    "CSZScore": cs_zscore,
}
