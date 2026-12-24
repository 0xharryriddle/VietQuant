"""Broad technical-indicator library (TA-Lib / pandas-ta / FiinQuant breadth), causal, pure Python.

Conventions follow :mod:`vietquant.features.indicators`: every function takes plain float
sequences, returns lists aligned to the input with ``None`` during warm-up, and the value at
index ``i`` uses only inputs at indices ``<= i`` (truncating the future never changes the
past; ``tests/test_indicators_ta.py`` checks this for every function).  Multi-output
indicators return a tuple of lists.

Choices that differ from a charting package's *display* are all about causality:

* :func:`ichimoku` shifts the senkou spans forward by ``displacement`` bars, so the span shown
  at bar ``t`` was computed at ``t - displacement`` (visible, not forward-looking).  The
  chikou span (close plotted ``displacement`` bars back) would need future data at the bar it
  is drawn on and is therefore not returned; use ``close[t - displacement]`` yourself.
* :func:`dpo` is the causal form ``close[t - (n // 2 + 1)] - SMA_n[t]``, not the centred one.

Exponential averages are seeded with the SMA of the first ``span`` values, like the existing
:func:`vietquant.features.indicators.ema` and TA-Lib's default.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Sequence

from vietquant.features.indicators import (
    Out,
    Series,
    _ema,
    _finite,
    _positive_float,
    _positive_int,
    _same_length,
    true_range,
    vwap_rolling,
)

__all__ = [
    "ad_line",
    "alma",
    "aroon",
    "aroon_osc",
    "cci",
    "chaikin_osc",
    "choppiness",
    "cmf",
    "coppock",
    "dema",
    "donchian",
    "dpo",
    "elder_ray",
    "ease_of_movement",
    "fisher",
    "force_index",
    "ht_dcperiod",
    "ht_trendline",
    "hma",
    "ichimoku",
    "kama",
    "keltner",
    "kst",
    "linreg",
    "linreg_angle",
    "linreg_intercept",
    "linreg_slope",
    "mass_index",
    "mfi",
    "pivot_points",
    "psar",
    "pvt",
    "roc",
    "rocp",
    "standard_error_bands",
    "stoch_rsi",
    "supertrend",
    "t3",
    "tema",
    "trix",
    "ultimate_oscillator",
    "vortex",
    "vwma",
    "williams_r",
    "zlema",
]


# --------------------------------------------------------------------------- helpers


def _check(**series: Series) -> int:
    n = _same_length(**series)
    for name, values in series.items():
        _finite(values, name)
    return n


def _check_volume(volume: Series) -> None:
    if any(v < 0.0 for v in volume):
        raise ValueError("volume must be non-negative")


def _sma_n(values: Sequence[float | None], window: int) -> Out:
    """Trailing mean that tolerates ``None`` (undefined if any value in the window is)."""
    out: Out = [None] * len(values)
    for i in range(window - 1, len(values)):
        chunk = values[i - window + 1 : i + 1]
        if None not in chunk:
            out[i] = math.fsum(chunk) / window
    return out


def _wma_n(values: Sequence[float | None], window: int) -> Out:
    denominator = window * (window + 1) / 2.0
    out: Out = [None] * len(values)
    for i in range(window - 1, len(values)):
        chunk = values[i - window + 1 : i + 1]
        if None not in chunk:
            out[i] = math.fsum(w * v for w, v in enumerate(chunk, 1)) / denominator
    return out


def _sum_n(values: Sequence[float | None], window: int) -> Out:
    out: Out = [None] * len(values)
    for i in range(window - 1, len(values)):
        chunk = values[i - window + 1 : i + 1]
        if None not in chunk:
            out[i] = math.fsum(chunk)
    return out


def _roc_raw(values: Series, window: int) -> Out:
    out: Out = [None] * len(values)
    for i in range(window, len(values)):
        if values[i - window] == 0.0:
            continue
        out[i] = values[i] / values[i - window] - 1.0
    return out


# --------------------------------------------------------------------------- momentum


def roc(close: Series, window: int = 10) -> Out:
    """Rate of change in percent, ``100 * (c[i] / c[i - window] - 1)`` (TA-Lib ``ROC``)."""
    _positive_int(window, "window")
    _finite(close, "close")
    return [None if v is None else 100.0 * v for v in _roc_raw(close, window)]


def rocp(close: Series, window: int = 10) -> Out:
    """Rate of change as a fraction, ``c[i] / c[i - window] - 1`` (TA-Lib ``ROCP``)."""
    _positive_int(window, "window")
    _finite(close, "close")
    return _roc_raw(close, window)


def williams_r(high: Series, low: Series, close: Series, window: int = 14) -> Out:
    """Williams %R in ``[-100, 0]``: ``-100 * (HH - close) / (HH - LL)``; flat range -> ``None``."""
    _positive_int(window, "window")
    n = _check(high=high, low=low, close=close)
    out: Out = [None] * n
    for i in range(window - 1, n):
        hh, ll = max(high[i - window + 1 : i + 1]), min(low[i - window + 1 : i + 1])
        if hh > ll:
            out[i] = -100.0 * (hh - close[i]) / (hh - ll)
    return out


def cci(high: Series, low: Series, close: Series, window: int = 20) -> Out:
    """Commodity channel index ``(TP - SMA(TP)) / (0.015 * mean deviation)``, ``TP = (H+L+C)/3``.

    Mean deviation is the mean absolute distance from the window mean.  Flat windows give
    ``None``.
    """
    _positive_int(window, "window")
    n = _check(high=high, low=low, close=close)
    tp = [(h + low_ + c) / 3.0 for h, low_, c in zip(high, low, close, strict=True)]
    out: Out = [None] * n
    for i in range(window - 1, n):
        chunk = tp[i - window + 1 : i + 1]
        mean = math.fsum(chunk) / window
        dev = math.fsum(abs(x - mean) for x in chunk) / window
        if dev > 0.0:
            out[i] = (tp[i] - mean) / (0.015 * dev)
    return out


def aroon(high: Series, low: Series, window: int = 25) -> tuple[Out, Out]:
    """Aroon ``(up, down)`` in ``[0, 100]``: ``100 * (window - bars since extreme) / window``.

    The look-back covers ``window + 1`` bars (TA-Lib ``AROON``); ties pick the most recent bar.
    """
    _positive_int(window, "window")
    n = _check(high=high, low=low)
    up: Out = [None] * n
    down: Out = [None] * n
    for i in range(window, n):
        hs, ls = high[i - window : i + 1], low[i - window : i + 1]
        since_high = next(k for k, v in enumerate(reversed(hs)) if v == max(hs))
        since_low = next(k for k, v in enumerate(reversed(ls)) if v == min(ls))
        up[i] = 100.0 * (window - since_high) / window
        down[i] = 100.0 * (window - since_low) / window
    return up, down


def aroon_osc(high: Series, low: Series, window: int = 25) -> Out:
    """Aroon oscillator ``up - down`` in ``[-100, 100]``."""
    up, down = aroon(high, low, window)
    return [None if u is None or d is None else u - d for u, d in zip(up, down, strict=True)]


def stoch_rsi(
    close: Series, rsi_window: int = 14, stoch_window: int = 14, d_window: int = 3
) -> tuple[Out, Out]:
    """Stochastic RSI ``(%K, %D)`` on a 0-100 scale: RSI's position in its own recent range.

    ``%D`` is the SMA of ``%K``.  A flat RSI window gives ``None``.
    """
    from vietquant.features.indicators import rsi

    _positive_int(stoch_window, "stoch_window")
    _positive_int(d_window, "d_window")
    r = rsi(close, rsi_window)
    n = len(r)
    k: Out = [None] * n
    for i in range(n):
        chunk = r[i - stoch_window + 1 : i + 1] if i >= stoch_window - 1 else [None]
        if None in chunk:
            continue
        hi, lo = max(chunk), min(chunk)
        if hi > lo:
            k[i] = min(100.0, max(0.0, 100.0 * (r[i] - lo) / (hi - lo)))
    return k, _sma_n(k, d_window)


def ultimate_oscillator(
    high: Series,
    low: Series,
    close: Series,
    short: int = 7,
    medium: int = 14,
    long: int = 28,
) -> Out:
    """Williams' ultimate oscillator ``100 * (4 A1 + 2 A2 + A3) / 7`` of buying-pressure ratios.

    ``BP = close - min(low, prev close)``, ``TR = max(high, prev close) - min(low, prev close)``,
    ``A_k = sum(BP, k) / sum(TR, k)``.  First value at index ``long``.
    """
    for name, value in (("short", short), ("medium", medium), ("long", long)):
        _positive_int(value, name)
    if not short < medium < long:
        raise ValueError("require short < medium < long")
    n = _check(high=high, low=low, close=close)
    bp: Out = [None] * n
    tr: Out = [None] * n
    for i in range(1, n):
        lo = min(low[i], close[i - 1])
        bp[i] = close[i] - lo
        tr[i] = max(high[i], close[i - 1]) - lo
    sums = [(_sum_n(bp, w), _sum_n(tr, w)) for w in (short, medium, long)]
    out: Out = [None] * n
    for i in range(long, n):
        avgs = []
        for sb, st in sums:
            b, t = sb[i], st[i]
            if b is None or not t:
                break
            avgs.append(b / t)
        else:
            out[i] = 100.0 * (4.0 * avgs[0] + 2.0 * avgs[1] + avgs[2]) / 7.0
    return out


def trix(close: Series, window: int = 15) -> Out:
    """TRIX: percent rate of change (one bar) of the triple-smoothed EMA."""
    _positive_int(window, "window")
    _finite(close, "close")
    e3 = _ema(_ema(_ema(close, window), window), window)
    out: Out = [None] * len(e3)
    for i in range(1, len(e3)):
        cur, prev = e3[i], e3[i - 1]
        if cur is not None and prev:
            out[i] = 100.0 * (cur / prev - 1.0)
    return out


def kst(
    close: Series,
    roc1: int = 10,
    roc2: int = 15,
    roc3: int = 20,
    roc4: int = 30,
    sma1: int = 10,
    sma2: int = 10,
    sma3: int = 10,
    sma4: int = 15,
    signal: int = 9,
) -> tuple[Out, Out]:
    """Pring's know-sure-thing ``(kst, signal)``: ``sum_k k * SMA(ROC_k)``; signal is its SMA."""
    _positive_int(signal, "signal")
    _finite(close, "close")
    parts = []
    for r, s in ((roc1, sma1), (roc2, sma2), (roc3, sma3), (roc4, sma4)):
        _positive_int(r, "roc")
        _positive_int(s, "sma")
        parts.append(_sma_n(roc(close, r), s))
    line: Out = [
        None
        if any(p[i] is None for p in parts)
        else math.fsum((k + 1) * p[i] for k, p in enumerate(parts))
        for i in range(len(close))
    ]
    return line, _sma_n(line, signal)


def coppock(close: Series, long_roc: int = 14, short_roc: int = 11, window: int = 10) -> Out:
    """Coppock curve: ``WMA(ROC(long_roc) + ROC(short_roc), window)`` (ROC in percent)."""
    _positive_int(long_roc, "long_roc")
    _positive_int(short_roc, "short_roc")
    _positive_int(window, "window")
    a, b = roc(close, long_roc), roc(close, short_roc)
    total: Out = [None if x is None or y is None else x + y for x, y in zip(a, b, strict=True)]
    return _wma_n(total, window)


def fisher(high: Series, low: Series, window: int = 10) -> tuple[Out, Out]:
    """Ehlers' Fisher transform ``(fisher, trigger)`` of the median price; trigger lags a bar.

    The median price is scaled to ``[-1, 1]`` over the trailing ``window`` bars, smoothed
    ``v = 0.66 * (x - 0.5) + 0.67 * v_prev`` (clipped to +/-0.999) and transformed
    ``F = 0.5 * ln((1 + v) / (1 - v)) + 0.5 * F_prev``.
    """
    _positive_int(window, "window")
    n = _check(high=high, low=low)
    mid = [(h + low_) / 2.0 for h, low_ in zip(high, low, strict=True)]
    f: Out = [None] * n
    trig: Out = [None] * n
    v = fprev = 0.0
    for i in range(window - 1, n):
        chunk = mid[i - window + 1 : i + 1]
        hi, lo = max(chunk), min(chunk)
        x = (mid[i] - lo) / (hi - lo) if hi > lo else 0.5
        v = max(-0.999, min(0.999, 0.66 * (x - 0.5) + 0.67 * v))
        value = 0.5 * math.log((1.0 + v) / (1.0 - v)) + 0.5 * fprev
        f[i] = value
        trig[i] = fprev if i > window - 1 else None
        fprev = value
    return f, trig


def dpo(close: Series, window: int = 20) -> Out:
    """Causal detrended price oscillator ``close[i - (window // 2 + 1)] - SMA_window[i]``."""
    from vietquant.features.indicators import sma

    _positive_int(window, "window")
    shift = window // 2 + 1
    average = sma(close, window)
    return [None if a is None or i < shift else close[i - shift] - a for i, a in enumerate(average)]


# --------------------------------------------------------------------------- moving averages


def dema(close: Series, window: int = 30) -> Out:
    """Double EMA ``2 * EMA - EMA(EMA)`` (TA-Lib ``DEMA``); first value at ``2 * (window - 1)``."""
    _positive_int(window, "window")
    _finite(close, "close")
    e1 = _ema(close, window)
    e2 = _ema(e1, window)
    return [None if a is None or b is None else 2.0 * a - b for a, b in zip(e1, e2, strict=True)]


def tema(close: Series, window: int = 30) -> Out:
    """Triple EMA ``3 E1 - 3 E2 + E3`` (TA-Lib ``TEMA``); first value at ``3 * (window - 1)``."""
    _positive_int(window, "window")
    _finite(close, "close")
    e1 = _ema(close, window)
    e2 = _ema(e1, window)
    e3 = _ema(e2, window)
    return [
        None if a is None or b is None or c is None else 3.0 * a - 3.0 * b + c
        for a, b, c in zip(e1, e2, e3, strict=True)
    ]


def t3(close: Series, window: int = 5, vfactor: float = 0.7) -> Out:
    """Tillson T3: six chained EMAs combined with the generalised-DEMA weights of ``vfactor``.

    ``T3 = c1 E6 + c2 E5 + c3 E4 + c4 E3`` with ``c1 = -a^3``, ``c2 = 3a^2 + 3a^3``,
    ``c3 = -6a^2 - 3a - 3a^3``, ``c4 = 1 + 3a + a^3 + 3a^2`` (``a = vfactor``).  The EMA chain is
    SMA-seeded at each stage (identical to TA-Lib's ``T3``).
    """
    _positive_int(window, "window")
    if not 0.0 <= vfactor <= 1.0:
        raise ValueError("vfactor must be in [0, 1]")
    _finite(close, "close")
    chain = [_ema(close, window)]
    for _ in range(5):
        chain.append(_ema(chain[-1], window))
    a = vfactor
    c1, c2 = -(a**3), 3 * a**2 + 3 * a**3
    c3, c4 = -6 * a**2 - 3 * a - 3 * a**3, 1 + 3 * a + a**3 + 3 * a**2
    e3, e4, e5, e6 = chain[2], chain[3], chain[4], chain[5]
    return [
        None if x6 is None else c1 * x6 + c2 * x5 + c3 * x4 + c4 * x3
        for x3, x4, x5, x6 in zip(e3, e4, e5, e6, strict=True)
    ]


def kama(close: Series, window: int = 10, fast: int = 2, slow: int = 30) -> Out:
    """Kaufman adaptive moving average (TA-Lib ``KAMA``); first value at index ``window``.

    ``ER = |c[i] - c[i-window]| / sum |dc|``; ``sc = (ER (f - s) + s)^2``, ``f = 2/(fast+1)``,
    ``s = 2/(slow+1)``;
    ``KAMA[i] = KAMA[i-1] + sc (c[i] - KAMA[i-1])`` seeded with ``c[window - 1]``.
    """
    _positive_int(window, "window")
    _positive_int(fast, "fast")
    _positive_int(slow, "slow")
    if fast >= slow:
        raise ValueError("fast must be smaller than slow")
    _finite(close, "close")
    n = len(close)
    out: Out = [None] * n
    if n <= window:
        return out
    f, s = 2.0 / (fast + 1.0), 2.0 / (slow + 1.0)
    previous = close[window - 1]
    for i in range(window, n):
        path = math.fsum(abs(close[j] - close[j - 1]) for j in range(i - window + 1, i + 1))
        er = abs(close[i] - close[i - window]) / path if path > 0.0 else 0.0
        sc = (er * (f - s) + s) ** 2
        previous = previous + sc * (close[i] - previous)
        out[i] = previous
    return out


def hma(close: Series, window: int = 16) -> Out:
    """Hull moving average ``WMA(2 WMA(n/2) - WMA(n), sqrt(n))`` (integer-rounded lengths)."""
    _positive_int(window, "window", 2)
    _finite(close, "close")
    half, root = max(1, window // 2), max(1, round(math.sqrt(window)))
    a, b = _wma_n(close, half), _wma_n(close, window)
    raw: Out = [None if x is None or y is None else 2.0 * x - y for x, y in zip(a, b, strict=True)]
    return _wma_n(raw, root)


def zlema(close: Series, window: int = 20) -> Out:
    """Zero-lag EMA: EMA of ``2 c[i] - c[i - lag]`` with ``lag = (window - 1) // 2``."""
    _positive_int(window, "window")
    _finite(close, "close")
    lag = (window - 1) // 2
    adjusted: Out = [
        None if i < lag else 2.0 * close[i] - close[i - lag] for i in range(len(close))
    ]
    return _ema(adjusted, window)


def vwma(close: Series, volume: Series, window: int = 20) -> Out:
    """Volume-weighted moving average ``sum(c v) / sum(v)`` over ``window`` bars."""
    return vwap_rolling(close, volume, window)


def alma(close: Series, window: int = 9, offset: float = 0.85, sigma: float = 6.0) -> Out:
    """Arnaud Legoux moving average: Gaussian weights centred at ``offset * (window - 1)``.

    ``w_k = exp(-(k - m)^2 / (2 s^2))`` for ``k = 0`` (oldest) ... ``window - 1`` (newest),
    ``m = offset (window - 1)``, ``s = window / sigma``; weights are normalised to sum to one.
    """
    _positive_int(window, "window")
    _positive_float(sigma, "sigma")
    if not 0.0 <= offset <= 1.0:
        raise ValueError("offset must be in [0, 1]")
    _finite(close, "close")
    m, s = offset * (window - 1), window / sigma
    weights = [math.exp(-((k - m) ** 2) / (2.0 * s * s)) for k in range(window)]
    total = math.fsum(weights)
    out: Out = [None] * len(close)
    for i in range(window - 1, len(close)):
        chunk = close[i - window + 1 : i + 1]
        out[i] = math.fsum(w * v for w, v in zip(weights, chunk, strict=True)) / total
    return out


def linreg(close: Series, window: int = 14) -> Out:
    """Trailing least-squares line evaluated at the newest bar (TA-Lib ``LINEARREG``)."""
    return _linreg(close, window)[3]


def linreg_slope(close: Series, window: int = 14) -> Out:
    """Slope of the trailing least-squares line, in price units per bar (``LINEARREG_SLOPE``)."""
    return _linreg(close, window)[0]


def linreg_intercept(close: Series, window: int = 14) -> Out:
    """Trailing regression line at the window's *oldest* bar (``LINEARREG_INTERCEPT``)."""
    return _linreg(close, window)[1]


def linreg_angle(close: Series, window: int = 14) -> Out:
    """Angle in degrees, ``atan(slope) * 180 / pi`` (``LINEARREG_ANGLE``); scale dependent."""
    return [None if s is None else math.degrees(math.atan(s)) for s in _linreg(close, window)[0]]


def _linreg(
    values: Series, window: int
) -> tuple[Out, Out, Out, Out]:  # slope, intercept, std-error, endpoint
    _positive_int(window, "window", 2)
    _finite(values, "values")
    n = len(values)
    slope: Out = [None] * n
    intercept: Out = [None] * n
    stderr: Out = [None] * n
    end: Out = [None] * n
    xbar = (window - 1) / 2.0
    sxx = math.fsum((k - xbar) ** 2 for k in range(window))
    for i in range(window - 1, n):
        chunk = values[i - window + 1 : i + 1]
        ybar = math.fsum(chunk) / window
        sxy = math.fsum((k - xbar) * (y - ybar) for k, y in enumerate(chunk))
        m = sxy / sxx
        b = ybar - m * xbar
        slope[i], intercept[i], end[i] = m, b, b + m * (window - 1)
        if window > 2:
            sse = math.fsum((y - (b + m * k)) ** 2 for k, y in enumerate(chunk))
            stderr[i] = math.sqrt(max(sse, 0.0) / (window - 2))
        else:
            stderr[i] = 0.0
    return slope, intercept, stderr, end


def standard_error_bands(
    close: Series, window: int = 21, num_se: float = 2.0, smooth: int = 3
) -> tuple[Out, Out, Out]:
    """Stoller standard-error bands ``(mid, upper, lower)``.

    ``mid`` is the ``smooth``-bar SMA of the regression endpoint; the band half-width is
    ``num_se`` times the ``smooth``-bar SMA of the regression's standard error of estimate
    (``sqrt(SSE / (window - 2))``).
    """
    _positive_int(smooth, "smooth")
    _positive_float(num_se, "num_se")
    _, _, se, end = _linreg(close, window)
    mid, width = _sma_n(end, smooth), _sma_n(se, smooth)
    upper: Out = [
        None if m is None or w is None else m + num_se * w for m, w in zip(mid, width, strict=True)
    ]
    lower: Out = [
        None if m is None or w is None else m - num_se * w for m, w in zip(mid, width, strict=True)
    ]
    return mid, upper, lower


# --------------------------------------------------------------------------- volume


def _mf_multiplier(high: float, low: float, close: float) -> float:
    return ((close - low) - (high - close)) / (high - low) if high > low else 0.0


def ad_line(high: Series, low: Series, close: Series, volume: Series) -> list[float]:
    """Accumulation/distribution: running sum of ``CLV * volume`` (``CLV = 0`` on flat bars)."""
    n = _check(high=high, low=low, close=close, volume=volume)
    _check_volume(volume)
    out, total = [0.0] * n, 0.0
    for i in range(n):
        total += _mf_multiplier(high[i], low[i], close[i]) * volume[i]
        out[i] = total
    return out


def chaikin_osc(
    high: Series,
    low: Series,
    close: Series,
    volume: Series,
    fast: int = 3,
    slow: int = 10,
) -> Out:
    """Chaikin oscillator ``EMA_fast(AD) - EMA_slow(AD)`` (TA-Lib ``ADOSC``).

    Both EMAs are seeded with the first AD value (not an SMA) and the first output is at index
    ``slow - 1``, as in TA-Lib.
    """
    _positive_int(fast, "fast")
    _positive_int(slow, "slow")
    if fast >= slow:
        raise ValueError("fast must be smaller than slow")
    ad = ad_line(high, low, close, volume)
    out: Out = [None] * len(ad)
    if not ad:
        return out
    kf, ks = 2.0 / (fast + 1.0), 2.0 / (slow + 1.0)
    ef = es = ad[0]
    for i in range(1, len(ad)):
        ef += kf * (ad[i] - ef)
        es += ks * (ad[i] - es)
        if i >= slow - 1:
            out[i] = ef - es
    return out


def cmf(high: Series, low: Series, close: Series, volume: Series, window: int = 20) -> Out:
    """Chaikin money flow ``sum(CLV * volume) / sum(volume)`` over ``window`` bars (``[-1, 1]``)."""
    _positive_int(window, "window")
    n = _check(high=high, low=low, close=close, volume=volume)
    _check_volume(volume)
    mfv = [_mf_multiplier(high[i], low[i], close[i]) * volume[i] for i in range(n)]
    out: Out = [None] * n
    for i in range(window - 1, n):
        total = math.fsum(volume[i - window + 1 : i + 1])
        if total > 0.0:
            out[i] = math.fsum(mfv[i - window + 1 : i + 1]) / total
    return out


def mfi(high: Series, low: Series, close: Series, volume: Series, window: int = 14) -> Out:
    """Money flow index in ``[0, 100]`` (TA-Lib ``MFI``); first value at index ``window``.

    ``TP = (H+L+C)/3``; raw flow ``TP * volume`` is positive when TP rose.  With no flow at all
    the value is ``0`` (TA-Lib convention).
    """
    _positive_int(window, "window")
    n = _check(high=high, low=low, close=close, volume=volume)
    _check_volume(volume)
    tp = [(high[i] + low[i] + close[i]) / 3.0 for i in range(n)]
    pos = [0.0] * n
    neg = [0.0] * n
    for i in range(1, n):
        flow = tp[i] * volume[i]
        if tp[i] > tp[i - 1]:
            pos[i] = flow
        elif tp[i] < tp[i - 1]:
            neg[i] = flow
    out: Out = [None] * n
    for i in range(window, n):
        p, q = math.fsum(pos[i - window + 1 : i + 1]), math.fsum(neg[i - window + 1 : i + 1])
        out[i] = 100.0 * p / (p + q) if p + q > 0.0 else 0.0
    return out


def pvt(close: Series, volume: Series) -> list[float]:
    """Price-volume trend: running sum of ``volume * (c[i] / c[i-1] - 1)`` (starts at 0)."""
    n = _check(close=close, volume=volume)
    _check_volume(volume)
    out, total = [0.0] * n, 0.0
    for i in range(1, n):
        if close[i - 1] != 0.0:
            total += volume[i] * (close[i] / close[i - 1] - 1.0)
        out[i] = total
    return out


def force_index(close: Series, volume: Series, window: int = 13) -> Out:
    """Elder's force index: EMA of ``(c[i] - c[i-1]) * volume[i]`` (``window=1``: raw force)."""
    _positive_int(window, "window")
    n = _check(close=close, volume=volume)
    _check_volume(volume)
    raw: Out = [None] + [(close[i] - close[i - 1]) * volume[i] for i in range(1, n)]
    return raw if window == 1 else _ema(raw, window)


def ease_of_movement(
    high: Series, low: Series, volume: Series, window: int = 14, scale: float = 1e8
) -> Out:
    """Ease of movement: SMA of ``midpoint move / box`` with ``box = volume / scale / (H - L)``.

    Bars with zero volume or zero range have no defined value (the SMA over them is ``None``).
    ``scale`` (default 1e8, the StockCharts convention) only rescales the output.
    """
    _positive_int(window, "window")
    _positive_float(scale, "scale")
    n = _check(high=high, low=low, volume=volume)
    _check_volume(volume)
    raw: Out = [None] * n
    for i in range(1, n):
        rng = high[i] - low[i]
        if volume[i] > 0.0 and rng > 0.0:
            move = (high[i] + low[i]) / 2.0 - (high[i - 1] + low[i - 1]) / 2.0
            raw[i] = move / ((volume[i] / scale) / rng)
    return _sma_n(raw, window)


# --------------------------------------------------------------------------- range / trend


def vortex(high: Series, low: Series, close: Series, window: int = 14) -> tuple[Out, Out]:
    """Vortex ``(VI+, VI-)``: ``sum |H - L_prev| / sum TR`` and ``sum |L - H_prev| / sum TR``."""
    _positive_int(window, "window")
    n = _check(high=high, low=low, close=close)
    tr = true_range(high, low, close)
    vmp: Out = [None] * n
    vmm: Out = [None] * n
    for i in range(1, n):
        vmp[i] = abs(high[i] - low[i - 1])
        vmm[i] = abs(low[i] - high[i - 1])
    trs: Out = [None, *tr[1:]] if n else []
    sp, sm, st = _sum_n(vmp, window), _sum_n(vmm, window), _sum_n(trs, window)
    plus: Out = [
        None if p is None or t is None or t <= 0.0 else p / t for p, t in zip(sp, st, strict=True)
    ]
    minus: Out = [
        None if m is None or t is None or t <= 0.0 else m / t for m, t in zip(sm, st, strict=True)
    ]
    return plus, minus


def mass_index(high: Series, low: Series, ema_window: int = 9, sum_window: int = 25) -> Out:
    """Dorsey's mass index: ``sum(EMA_9(H-L) / EMA_9(EMA_9(H-L)), 25)``."""
    _positive_int(ema_window, "ema_window")
    _positive_int(sum_window, "sum_window")
    _check(high=high, low=low)
    rng = [h - low_ for h, low_ in zip(high, low, strict=True)]
    e1 = _ema(rng, ema_window)
    e2 = _ema(e1, ema_window)
    ratio: Out = [None if a is None or not b else a / b for a, b in zip(e1, e2, strict=True)]
    return _sum_n(ratio, sum_window)


def donchian(high: Series, low: Series, window: int = 20) -> tuple[Out, Out, Out]:
    """Donchian channel ``(upper, middle, lower)``: trailing highest high / lowest low."""
    _positive_int(window, "window")
    n = _check(high=high, low=low)
    upper: Out = [None] * n
    middle: Out = [None] * n
    lower: Out = [None] * n
    for i in range(window - 1, n):
        hh, ll = max(high[i - window + 1 : i + 1]), min(low[i - window + 1 : i + 1])
        upper[i], lower[i], middle[i] = hh, ll, (hh + ll) / 2.0
    return upper, middle, lower


def keltner(
    high: Series,
    low: Series,
    close: Series,
    window: int = 20,
    atr_window: int = 10,
    multiplier: float = 2.0,
) -> tuple[Out, Out, Out]:
    """Keltner channel ``(mid, upper, lower)``: ``EMA(close, window) +/- multiplier * ATR``."""
    from vietquant.features.indicators import atr, ema

    _positive_float(multiplier, "multiplier")
    mid, a = ema(close, window), atr(high, low, close, atr_window)
    upper: Out = [
        None if x is None or y is None else x + multiplier * y for x, y in zip(mid, a, strict=True)
    ]
    lower: Out = [
        None if x is None or y is None else x - multiplier * y for x, y in zip(mid, a, strict=True)
    ]
    return mid, upper, lower


def choppiness(high: Series, low: Series, close: Series, window: int = 14) -> Out:
    """Choppiness ``100 * log10(sum TR / (HH - LL)) / log10(window)``: ~0 trending, ~100 choppy."""
    _positive_int(window, "window", 2)
    n = _check(high=high, low=low, close=close)
    tr = true_range(high, low, close)
    out: Out = [None] * n
    for i in range(window - 1, n):
        hh, ll = max(high[i - window + 1 : i + 1]), min(low[i - window + 1 : i + 1])
        if hh > ll:
            out[i] = (
                100.0
                * math.log10(math.fsum(tr[i - window + 1 : i + 1]) / (hh - ll))
                / math.log10(window)
            )
    return out


def elder_ray(high: Series, low: Series, close: Series, window: int = 13) -> tuple[Out, Out]:
    """Elder ray ``(bull power, bear power)`` = ``(high - EMA(close), low - EMA(close))``."""
    from vietquant.features.indicators import ema

    _same_length(high=high, low=low, close=close)
    _finite(high, "high")
    _finite(low, "low")
    e = ema(close, window)
    bull: Out = [None if x is None else h - x for h, x in zip(high, e, strict=True)]
    bear: Out = [None if x is None else low_ - x for low_, x in zip(low, e, strict=True)]
    return bull, bear


def supertrend(
    high: Series, low: Series, close: Series, window: int = 10, multiplier: float = 3.0
) -> tuple[Out, Out]:
    """Supertrend ``(line, direction)``; direction ``+1`` (line is the lower band) or ``-1``.

    Bands are ``(H+L)/2 +/- multiplier * ATR``.  The final upper band only moves down (and the
    lower only up) unless the previous close broke it; the trend flips when the close crosses
    the active band.  The first trend (at the first ATR bar) is ``+1`` if the close is at or
    above the median price, else ``-1``.
    """
    from vietquant.features.indicators import atr

    _positive_float(multiplier, "multiplier")
    n = _check(high=high, low=low, close=close)
    a = atr(high, low, close, window)
    line: Out = [None] * n
    direction: Out = [None] * n
    fu = fl = 0.0
    trend = 0
    for i in range(n):
        band = a[i]
        if band is None:
            continue
        mid = (high[i] + low[i]) / 2.0
        bu, bl = mid + multiplier * band, mid - multiplier * band
        if trend == 0:
            fu, fl = bu, bl
            trend = 1 if close[i] >= mid else -1
        else:
            pfu, pfl = fu, fl
            fu = bu if bu < pfu or close[i - 1] > pfu else pfu
            fl = bl if bl > pfl or close[i - 1] < pfl else pfl
            if trend == 1 and close[i] < fl:
                trend = -1
            elif trend == -1 and close[i] > fu:
                trend = 1
        line[i] = fl if trend == 1 else fu
        direction[i] = float(trend)
    return line, direction


def psar(
    high: Series,
    low: Series,
    start: float = 0.02,
    increment: float = 0.02,
    maximum: float = 0.2,
) -> tuple[Out, Out]:
    """Wilder's parabolic SAR ``(sar, direction)`` after TA-Lib ``SAR`` (first value at index 1).

    ``direction`` is ``+1`` while long (SAR below price) and ``-1`` while short.  The initial
    direction comes from bar 1's directional movement; on a reversal SAR jumps to the prior
    extreme point (clamped outside the last two bars' range) and the acceleration factor
    resets to ``start``.
    """
    for name, value in (("start", start), ("increment", increment), ("maximum", maximum)):
        _positive_float(value, name)
    if start > maximum:
        raise ValueError("start must not exceed maximum")
    n = _check(high=high, low=low)
    sar_out: Out = [None] * n
    dir_out: Out = [None] * n
    if n < 2:
        return sar_out, dir_out
    plus_dm, minus_dm = high[1] - high[0], low[0] - low[1]
    is_long = not (minus_dm > 0.0 and minus_dm > plus_dm)
    if is_long:
        ep, sar = high[1], low[0]
    else:
        ep, sar = low[1], high[0]
    af = start
    new_high, new_low = high[1], low[1]
    prev_high, prev_low = high[0], low[0]
    for i in range(1, n):
        if i > 1:
            prev_high, prev_low = new_high, new_low
            new_high, new_low = high[i], low[i]
        if is_long:
            if new_low <= sar:
                is_long = False
                sar = max(ep, prev_high, new_high)
                sar_out[i], dir_out[i] = sar, -1.0
                af, ep = start, new_low
                sar = sar + af * (ep - sar)
                sar = max(sar, prev_high, new_high)
            else:
                sar_out[i], dir_out[i] = sar, 1.0
                if new_high > ep:
                    ep = new_high
                    af = min(af + increment, maximum)
                sar = sar + af * (ep - sar)
                sar = min(sar, prev_low, new_low) if i > 1 else sar
        else:
            if new_high >= sar:
                is_long = True
                sar = min(ep, prev_low, new_low)
                sar_out[i], dir_out[i] = sar, 1.0
                af, ep = start, new_high
                sar = sar + af * (ep - sar)
                sar = min(sar, prev_low, new_low)
            else:
                sar_out[i], dir_out[i] = sar, -1.0
                if new_low < ep:
                    ep = new_low
                    af = min(af + increment, maximum)
                sar = sar + af * (ep - sar)
                sar = max(sar, prev_high, new_high) if i > 1 else sar
    return sar_out, dir_out


def ichimoku(
    high: Series,
    low: Series,
    close: Series,
    tenkan: int = 9,
    kijun: int = 26,
    senkou_b: int = 52,
    displacement: int = 26,
) -> tuple[Out, Out, Out, Out]:
    """Causal Ichimoku ``(tenkan, kijun, senkou_a, senkou_b)``.

    ``tenkan`` / ``kijun`` / raw span B are midpoints of the trailing highest high and lowest
    low.  The senkou spans are the *displaced* values: ``senkou_a[t] = (tenkan + kijun) / 2``
    computed at ``t - displacement`` (likewise B), i.e. exactly the cloud a chart draws above
    bar ``t`` -- nothing from the future.  There is no chikou output (see module docstring).
    ``close`` only validates alignment.
    """
    for name, value in (("tenkan", tenkan), ("kijun", kijun), ("senkou_b", senkou_b)):
        _positive_int(value, name)
    _positive_int(displacement, "displacement", 0)
    n = _check(high=high, low=low, close=close)

    def midpoint(w: int) -> Out:
        out: Out = [None] * n
        for i in range(w - 1, n):
            out[i] = (max(high[i - w + 1 : i + 1]) + min(low[i - w + 1 : i + 1])) / 2.0
        return out

    t, k, b = midpoint(tenkan), midpoint(kijun), midpoint(senkou_b)
    raw_a: Out = [
        None if x is None or y is None else (x + y) / 2.0 for x, y in zip(t, k, strict=True)
    ]

    def shift(values: Out) -> Out:
        return [None] * min(displacement, n) + values[: max(0, n - displacement)]

    return t, k, shift(raw_a), shift(b)


# --------------------------------------------------------------------------- pivots


def pivot_points(
    high: Series,
    low: Series,
    close: Series,
    kind: str = "classic",
    session: Sequence[Hashable] | None = None,
) -> tuple[Out, Out, Out, Out, Out, Out, Out]:
    """Pivot levels ``(pp, r1, r2, r3, s1, s2, s3)`` from the *previous* session's H/L/C.

    ``kind``: ``classic`` (``P = (H+L+C)/3``, ``R1 = 2P - L``, ``S1 = 2P - H``,
    ``R2/S2 = P +/- (H-L)``,
    ``R3 = H + 2(P - L)``, ``S3 = L - 2(H - P)``), ``fibonacci`` (``P +/- 0.382, 0.618, 1.0`` of the
    range) or ``camarilla`` (``C +/- range * 1.1 / 12, / 6, / 4``; ``pp`` is the classic pivot).
    Without ``session`` every bar is a session (daily bars); otherwise bars sharing a ``session``
    label (consecutive) are aggregated and levels apply from the next session on.  Values are
    ``None`` until a full previous session exists, so the current session never leaks in.
    """
    if kind not in ("classic", "fibonacci", "camarilla"):
        raise ValueError("kind must be classic, fibonacci or camarilla")
    n = _check(high=high, low=low, close=close)
    if session is not None and len(session) != n:
        raise ValueError("session must align with the price series")
    cols: list[Out] = [[None] * n for _ in range(7)]
    prev: tuple[float, float, float] | None = None
    cur: list[float] | None = None
    cur_key: Hashable = object()
    for i in range(n):
        key = i if session is None else session[i]
        if key != cur_key:
            if cur is not None:
                prev = (cur[0], cur[1], cur[2])
            cur, cur_key = [high[i], low[i], close[i]], key
        else:
            assert cur is not None
            cur[0], cur[1], cur[2] = max(cur[0], high[i]), min(cur[1], low[i]), close[i]
        if prev is None:
            continue
        for col, v in zip(cols, _pivot_levels(*prev, kind), strict=True):
            col[i] = v
    pp, r1, r2, r3, s1, s2, s3 = cols
    return pp, r1, r2, r3, s1, s2, s3


def _pivot_levels(h: float, low: float, c: float, kind: str) -> tuple[float, ...]:
    p, r = (h + low + c) / 3.0, h - low
    if kind == "classic":
        return p, 2 * p - low, p + r, h + 2 * (p - low), 2 * p - h, p - r, low - 2 * (h - p)
    if kind == "fibonacci":
        return p, p + 0.382 * r, p + 0.618 * r, p + r, p - 0.382 * r, p - 0.618 * r, p - r
    k = (1.1 / 12.0, 1.1 / 6.0, 1.1 / 4.0)
    return (p, *(c + r * f for f in k), *(c - r * f for f in k))


# --------------------------------------------------------------------------- Hilbert transform


def _hilbert(close: Series, first: int = 12) -> tuple[Out, Out]:
    """Ehlers' MESA-style Hilbert discriminator used by TA-Lib's ``HT_*`` family.

    Returns ``(rounded cycle period, smoothed period)``; the period is first reported at
    index 32.  Follows Ehlers' recursion (4-bar WMA price, FIR Hilbert transform with
    period-adaptive gain, homodyne discriminator, clamping to [6, 50] bars and 1.5x / 0.67x of
    the previous period).  Matches TA-Lib to rounding (see ``tests/test_indicators_talib.py``).
    ``first`` is the bar where the zero-initialised recursion starts: 12 for ``HT_DCPERIOD``,
    37 for ``HT_TRENDLINE`` (TA-Lib's longer pre-roll).
    """
    n = len(close)
    smooth = [0.0] * n
    detr = [0.0] * n
    q1s = [0.0] * n
    i1s = [0.0] * n
    ji = [0.0] * n
    jq = [0.0] * n
    i2 = [0.0] * n
    q2 = [0.0] * n
    re = [0.0] * n
    im = [0.0] * n
    period = [0.0] * n
    sp = [0.0] * n
    dcp: Out = [None] * n
    spo: Out = [None] * n

    def hil(x: list[float], i: int, adj: float) -> float:
        return (0.0962 * x[i] + 0.5769 * x[i - 2] - 0.5769 * x[i - 4] - 0.0962 * x[i - 6]) * adj

    for i in range(3, n):
        if i < first:  # TA-Lib starts the recursion with zeroed filter state: bar 12 for
            # HT_DCPERIOD, bar 37 for HT_TRENDLINE (its longer pre-roll)
            continue
        smooth[i] = (4 * close[i] + 3 * close[i - 1] + 2 * close[i - 2] + close[i - 3]) / 10.0
        adj = 0.075 * period[i - 1] + 0.54
        detr[i] = hil(smooth, i, adj)
        q1s[i] = hil(detr, i, adj)
        i1s[i] = detr[i - 3]
        ji[i] = hil(i1s, i, adj)
        jq[i] = hil(q1s, i, adj)
        i2[i] = 0.2 * (i1s[i] - jq[i]) + 0.8 * i2[i - 1]
        q2[i] = 0.2 * (q1s[i] + ji[i]) + 0.8 * q2[i - 1]
        re[i] = 0.2 * (i2[i] * i2[i - 1] + q2[i] * q2[i - 1]) + 0.8 * re[i - 1]
        im[i] = 0.2 * (i2[i] * q2[i - 1] - q2[i] * i2[i - 1]) + 0.8 * im[i - 1]
        p = period[i - 1]
        if im[i] != 0.0 and re[i] != 0.0:
            p = 360.0 / math.degrees(math.atan(im[i] / re[i]))
        prev = period[i - 1]
        p = min(p, 1.5 * prev)
        p = max(p, 0.67 * prev)
        p = min(max(p, 6.0), 50.0)
        period[i] = 0.2 * p + 0.8 * prev
        sp[i] = 0.33 * period[i] + 0.67 * sp[i - 1]
        if i >= 32:
            dcp[i] = float(int(sp[i] + 0.5))
            spo[i] = sp[i]
    return dcp, spo


def ht_dcperiod(close: Series) -> Out:
    """Hilbert-transform dominant cycle period in bars (``HT_DCPERIOD``, smoothed, fractional)."""
    _finite(close, "close")
    return _hilbert(close)[1]


def ht_trendline(close: Series) -> Out:
    """Hilbert-transform instantaneous trendline (TA-Lib ``HT_TRENDLINE``); starts at index 63.

    The mean of the close over the dominant cycle, smoothed by a 4-bar WMA.
    """
    _finite(close, "close")
    n = len(close)
    _, dcp = _hilbert(close, 37)
    it: Out = [None] * n
    for i in range(60, n):
        w = max(1, int(dcp[i] + 0.5))
        w = min(w, i + 1)
        it[i] = math.fsum(close[i - w + 1 : i + 1]) / w
    out: Out = [None] * n
    for i in range(63, n):
        a, b, c, d = it[i], it[i - 1], it[i - 2], it[i - 3]
        if a is not None and b is not None and c is not None and d is not None:
            out[i] = (4 * a + 3 * b + 2 * c + d) / 10.0
    return out
