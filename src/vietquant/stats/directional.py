"""Directionality (trend vs. mean reversion) indicators and tests.

Every rolling function here is **causal**: entry ``i`` uses inputs ``0..i`` only and warm-up
entries are ``None``.  ``variance_ratio_test`` and ``hurst_exponent`` are whole-sample
statistics; use their ``rolling_*`` / ``variance_ratio`` counterparts for decisions.

References: Kaufman (efficiency ratio); Wilder (ADX); Lo & MacKinlay (1988), "Stock market
prices do not follow random walks"; Anis & Lloyd (1976) / Peters (1994) for the R/S
small-sample correction; Peng et al. (1994) for DFA.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import lru_cache
from operator import mul
from typing import Any

from vietquant.stats._validate import finite_series, int_at_least, same_length
from vietquant.stats.distributions import normal_cdf

Out = list[float | None]


def efficiency_ratio(close: Sequence[float], window: int) -> Out:
    """Kaufman efficiency ratio ``|c[t] - c[t-w]| / sum |c[i] - c[i-1]|`` in ``[0, 1]``.

    1 = perfectly directional, near 0 = noisy / mean-reverting.  ``None`` for the first
    ``window`` bars and where the path length is zero.
    """
    int_at_least(window, "window")
    c = finite_series(close, "close")
    out: Out = [None] * len(c)
    steps = [0.0] + [abs(c[i] - c[i - 1]) for i in range(1, len(c))]
    path = 0.0
    for i in range(1, len(c)):
        path += steps[i]
        if i > window:
            path -= steps[i - window]
        if i >= window and path > 1e-12 * max(1.0, abs(c[i])):
            out[i] = abs(c[i] - c[i - window]) / path
    return out


def adx(
    high: Sequence[float], low: Sequence[float], close: Sequence[float], window: int = 14
) -> tuple[Out, Out, Out]:
    """Wilder's ADX with ``+DI`` and ``-DI``; returns ``(adx, plus_di, minus_di)``.

    ``+DI/-DI`` first appear at index ``window``; ADX at ``2 * window - 1``, seeded as TA-Lib
    does: the sum of the first ``window`` DX values over ``window``, where a bar without a DX
    (zero smoothed true range, a flat start) counts as 0.  Later bars without a DX keep the
    previous ADX.  Values are in ``[0, 100]``.  Causal.
    """
    int_at_least(window, "window")
    n = same_length(high=high, low=low, close=close)
    h, lo, c = (finite_series(s, nm) for s, nm in ((high, "high"), (low, "low"), (close, "close")))
    adx_out: Out = [None] * n
    plus: Out = [None] * n
    minus: Out = [None] * n
    if n <= window:
        return adx_out, plus, minus
    tr, pdm, mdm = [0.0] * n, [0.0] * n, [0.0] * n
    for i in range(1, n):
        up, down = h[i] - h[i - 1], lo[i - 1] - lo[i]
        pdm[i] = up if up > down and up > 0.0 else 0.0
        mdm[i] = down if down > up and down > 0.0 else 0.0
        tr[i] = max(h[i] - lo[i], abs(h[i] - c[i - 1]), abs(lo[i] - c[i - 1]))
    # plain running additions, never sum(): Python 3.12+ compensates sum() of floats, and these
    # are the additions of TA-Lib and of the streaming StreamADX
    s_tr = s_p = s_m = 0.0
    for i in range(1, window + 1):
        s_tr += tr[i]
        s_p += pdm[i]
        s_m += mdm[i]
    value = 0.0  # the sum of the first ``window`` DX values until the seed bar
    for i in range(window, n):
        if i > window:
            s_tr += tr[i] - s_tr / window
            s_p += pdm[i] - s_p / window
            s_m += mdm[i] - s_m / window
        dx: float | None = None
        if s_tr <= 0.0:
            plus[i] = minus[i] = 0.0
        else:
            p, m = 100.0 * s_p / s_tr, 100.0 * s_m / s_tr
            plus[i], minus[i] = p, m
            dx = 100.0 * abs(p - m) / (p + m) if p + m > 0.0 else 0.0
        if i <= 2 * window - 1:
            if dx is not None:
                value += dx
            if i < 2 * window - 1:
                continue
            value /= window
        elif dx is not None:
            value = (value * (window - 1) + dx) / window
        adx_out[i] = value
    return adx_out, plus, minus


def _vr_pieces(r: Sequence[float], q: int) -> tuple[float, float, float]:
    """Return ``(vr, mean, var1)`` using the Lo-MacKinlay unbiased estimators."""
    t = len(r)
    mu = sum(r) / t
    var1 = sum((v - mu) ** 2 for v in r) / (t - 1)
    cum = [0.0]
    for v in r:
        cum.append(cum[-1] + v)
    m = q * (t - q + 1) * (1.0 - q / t)
    varq = sum((cum[k] - cum[k - q] - q * mu) ** 2 for k in range(q, t + 1)) / m
    flat = var1 <= 1e-24 * mu * mu or var1 == 0.0
    return (math.nan if flat else varq / var1), mu, var1


def variance_ratio(returns: Sequence[float | None], q: int, window: int) -> Out:
    """Rolling Lo-MacKinlay variance ratio over the trailing ``window`` returns.

    ``VR(q) = Var(q-period return) / (q * Var(1-period return))``: ``> 1`` trending
    (positive autocorrelation), ``< 1`` mean reverting, ``≈ 1`` random walk.  Windows that
    contain ``None`` (e.g. the first return) or zero variance give ``None``.  Causal.
    """
    int_at_least(q, "q", 2)
    int_at_least(window, "window", q + 2)
    out: Out = [None] * len(returns)
    bad = 0
    for i, v in enumerate(returns):
        bad += v is None
        if i >= window:
            bad -= returns[i - window] is None
        if i >= window - 1 and not bad:
            vr = _vr_pieces(returns[i - window + 1 : i + 1], q)[0]  # type: ignore[arg-type]
            out[i] = None if math.isnan(vr) else vr
    return out


def variance_ratio_test(returns: Sequence[float], q: int) -> dict[str, float]:
    """Lo-MacKinlay (1988) test of ``VR(q) = 1`` for a whole sample of returns.

    Returns ``vr``, the homoskedastic statistic ``z`` and the heteroskedasticity-robust
    ``z_robust`` (both asymptotically standard normal under the random-walk null) with
    two-sided p-values ``p_value`` and ``p_value_robust``.  Not causal (whole sample).
    """
    int_at_least(q, "q", 2)
    r = finite_series(returns, "returns", minimum=q + 2)
    t = len(r)
    vr, mu, _ = _vr_pieces(r, q)
    if math.isnan(vr):
        raise ValueError("returns are constant; variance ratio is undefined")
    phi = 2.0 * (2 * q - 1) * (q - 1) / (3.0 * q * t)
    z = (vr - 1.0) / math.sqrt(phi)
    d = [(v - mu) ** 2 for v in r]
    denom = sum(d) ** 2
    theta = 0.0
    for j in range(1, q):
        delta = t * sum(d[k] * d[k - j] for k in range(j, t)) / denom
        theta += (2.0 * (q - j) / q) ** 2 * delta
    z_robust = (vr - 1.0) * math.sqrt(t / theta) if theta > 0.0 else math.nan
    return {
        "vr": vr,
        "z": z,
        "z_robust": z_robust,
        "p_value": 2.0 * (1.0 - normal_cdf(abs(z))),
        "p_value_robust": 2.0 * (1.0 - normal_cdf(abs(z_robust)))
        if not math.isnan(z_robust)
        else math.nan,
    }


# ------------------------------------------------------------------------------- Hurst


def _sizes(lo: int, hi: int, count: int = 12) -> list[int]:
    if hi < lo * 2:
        raise ValueError(f"series too short for min_window={lo} (largest window {hi})")
    sizes = sorted({round(lo * (hi / lo) ** (k / (count - 1))) for k in range(count)})
    if len(sizes) < 3:
        raise ValueError("series too short to estimate a Hurst exponent")
    return sizes


@lru_cache(maxsize=4096)
def _expected_rs(n: int) -> float:
    """Anis-Lloyd expected R/S of ``n`` iid observations."""
    s = sum(math.sqrt((n - i) / i) for i in range(1, n))
    return math.exp(math.lgamma((n - 1) / 2.0) - math.lgamma(n / 2.0)) / math.sqrt(math.pi) * s


def _slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / sxx


def _rs_hurst(x: Sequence[float], min_window: int, correct: bool) -> float:
    n = len(x)
    log_n: list[float] = []
    log_rs: list[float] = []
    for size in _sizes(min_window, n // 2):
        values = []
        for start in range(0, n - size + 1, size):
            chunk = x[start : start + size]
            mu = sum(chunk) / size
            run = lo = hi = 0.0
            ss = 0.0
            for v in chunk:
                dv = v - mu
                run += dv
                ss += dv * dv
                lo, hi = min(lo, run), max(hi, run)
            if ss > 0.0:
                values.append((hi - lo) / math.sqrt(ss / size))
        if not values:
            continue
        avg = sum(values) / len(values)
        log_n.append(math.log(size))
        log_rs.append(math.log(avg) - (math.log(_expected_rs(size)) if correct else 0.0))
    if len(log_n) < 3:
        raise ValueError("x is (nearly) constant; Hurst exponent is undefined")
    slope = _slope(log_n, log_rs)
    return slope + 0.5 if correct else slope


def _dfa_hurst(x: Sequence[float], min_window: int) -> float:
    n = len(x)
    mu = sum(x) / n
    profile = []
    run = 0.0
    for v in x:
        run += v - mu
        profile.append(run)
    log_s: list[float] = []
    log_f: list[float] = []
    for size in _sizes(min_window, n // 4):
        tm = (size - 1) / 2.0
        sxx = size * (size * size - 1) / 12.0
        ss = 0.0
        boxes = 0
        for start in range(0, n - size + 1, size):
            y = profile[start : start + size]
            ym = sum(y) / size
            sxy = sum(map(mul, range(size), y)) - tm * size * ym
            b = sxy / sxx
            ss += sum((v - ym - b * (t - tm)) ** 2 for t, v in enumerate(y))
            boxes += 1
        f2 = ss / (boxes * size)
        if f2 > 0.0:
            log_s.append(math.log(size))
            log_f.append(0.5 * math.log(f2))
    if len(log_s) < 3:
        raise ValueError("x is (nearly) constant; Hurst exponent is undefined")
    return _slope(log_s, log_f)


def hurst_exponent(
    x: Sequence[float],
    *,
    method: str = "rs",
    min_window: int = 8,
    correct: bool = True,
) -> float:
    """Hurst exponent of a series of **increments** (e.g. log returns): 0.5 = random walk,
    ``> 0.5`` persistent / trending, ``< 0.5`` anti-persistent / mean reverting.

    ``method="rs"`` is rescaled-range analysis; with ``correct=True`` (default) the Anis-Lloyd
    expected R/S of iid noise is divided out, removing the well-known upward small-sample bias
    (otherwise iid noise reads ≈ 0.55-0.6).  ``method="dfa"`` is detrended fluctuation
    analysis of the integrated series (``correct`` is ignored).  Whole-sample: use
    :func:`rolling_hurst` for a causal estimate.
    """
    int_at_least(min_window, "min_window", 4)
    values = finite_series(x, "x", minimum=2 * min_window)
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / len(values)
    if var <= 1e-24 * mean * mean or var == 0.0:
        raise ValueError("x is constant; Hurst exponent is undefined")
    if method == "rs":
        return _rs_hurst(values, min_window, correct)
    if method == "dfa":
        return _dfa_hurst(values, min_window)
    raise ValueError(f"method must be 'rs' or 'dfa', got {method!r}")


def rolling_hurst(
    x: Sequence[float | None],
    window: int,
    *,
    method: str = "rs",
    min_window: int = 8,
    correct: bool = True,
) -> Out:
    """Hurst exponent of the trailing ``window`` increments (causal); ``None`` in warm-up.

    Windows containing ``None`` or too flat to estimate give ``None``.  Estimates from short
    windows are noisy: judge them by percentile rank rather than against 0.5 directly.
    """
    int_at_least(window, "window", 4 * min_window)
    if method not in ("rs", "dfa"):
        raise ValueError(f"method must be 'rs' or 'dfa', got {method!r}")
    out: Out = [None] * len(x)
    bad = 0
    for i, v in enumerate(x):
        bad += v is None
        if i >= window:
            bad -= x[i - window] is None
        if i >= window - 1 and not bad:
            try:
                out[i] = hurst_exponent(
                    x[i - window + 1 : i + 1],  # type: ignore[arg-type]
                    method=method,
                    min_window=min_window,
                    correct=correct,
                )
            except ValueError:
                out[i] = None
    return out


def rolling_regression(y: Sequence[float | None], window: int) -> tuple[Out, Out, Out]:
    """Trailing OLS of ``y`` on the bar index: returns ``(slope, r2, t_stat)``.

    Pass log prices to measure trend: ``slope`` is then the average log return per bar and
    ``r2`` the straightness of the trend.  ``t_stat`` is the slope's t-statistic (``None`` for
    a perfect fit).  Causal; ``None`` in warm-up or for windows holding ``None``/flat data.
    """
    int_at_least(window, "window", 3)
    n = len(y)
    slope: Out = [None] * n
    r2: Out = [None] * n
    tstat: Out = [None] * n
    tm = (window - 1) / 2.0
    sxx = window * (window * window - 1) / 12.0
    idx = range(window)
    bad = 0
    for i, v in enumerate(y):
        bad += v is None
        if i >= window:
            bad -= y[i - window] is None
        if i < window - 1 or bad:
            continue
        w: Any = y[i - window + 1 : i + 1]
        ym = sum(w) / window
        sxy = sum(map(mul, idx, w)) - tm * window * ym
        syy = sum((v2 - ym) ** 2 for v2 in w)
        slope[i] = sxy / sxx
        if syy <= 1e-24 * max(1.0, ym * ym):
            slope[i] = 0.0
            continue
        rr = min(1.0, sxy * sxy / (sxx * syy))
        r2[i] = rr
        if rr < 1.0 - 1e-12:
            tstat[i] = math.copysign(math.sqrt(rr * (window - 2) / (1.0 - rr)), sxy)
    return slope, r2, tstat
