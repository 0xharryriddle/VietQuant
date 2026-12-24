"""Technical indicators and rolling statistics over plain float sequences.

Every function returns a list the same length as its input.  Entry ``i`` depends only on
inputs ``0..i`` (no look-ahead); entries that cannot be computed yet (warm-up) or are
undefined (e.g. a zero-variance z-score) are ``None``.  Inputs must be finite floats except
where noted (``rolling_beta``, ``rolling_correlation`` and ``amihud_illiquidity`` accept
``None`` entries, such as the warm-up of :func:`returns`, and yield ``None`` for any window
that contains one).
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence

from vietquant.analytics import drawdown_series
from vietquant.stats import directional as _stats_directional
from vietquant.stats import volatility as _stats_volatility

Series = Sequence[float]
Out = list[float | None]

_LN2 = math.log(2.0)


# --------------------------------------------------------------------------- validation


def _positive_int(value: int, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def _nonneg_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def _positive_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not value > 0:
        raise ValueError(f"{name} must be a positive number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


def _same_length(**series: Sequence[object]) -> int:
    lengths = {name: len(values) for name, values in series.items()}
    if len(set(lengths.values())) > 1:
        detail = ", ".join(f"{k}={v}" for k, v in lengths.items())
        raise ValueError(f"series must have equal length ({detail})")
    return next(iter(lengths.values()))


def _finite(values: Series, name: str) -> None:
    for v in values:
        if v is None or not math.isfinite(v):
            raise ValueError(f"{name} must contain only finite numbers")


def _positive_prices(values: Series, name: str) -> None:
    for v in values:
        if v is None or not math.isfinite(v) or v <= 0.0:
            raise ValueError(f"{name} must contain only positive finite numbers")


# --------------------------------------------------------------------------- returns


def returns(values: Series, periods: int = 1) -> Out:
    """Simple return ``v[i] / v[i - periods] - 1``; prices must be positive."""
    _positive_int(periods, "periods")
    _positive_prices(values, "values")
    return [
        values[i] / values[i - periods] - 1.0 if i >= periods else None for i in range(len(values))
    ]


def log_returns(values: Series, periods: int = 1) -> Out:
    """Log return ``ln(v[i] / v[i - periods])``; prices must be positive."""
    _positive_int(periods, "periods")
    _positive_prices(values, "values")
    return [
        math.log(values[i] / values[i - periods]) if i >= periods else None
        for i in range(len(values))
    ]


# --------------------------------------------------------------------------- moving averages


def sma(values: Series, window: int) -> Out:
    """Simple moving average over the trailing ``window`` values."""
    _positive_int(window, "window")
    _finite(values, "values")
    out: Out = [None] * len(values)
    for i in range(window - 1, len(values)):
        out[i] = math.fsum(values[i - window + 1 : i + 1]) / window
    return out


def ema(values: Series, span: int) -> Out:
    """Exponential moving average, ``alpha = 2 / (span + 1)``.

    Seeded with the SMA of the first ``span`` values (so the first defined entry is at index
    ``span - 1``), then ``e[i] = alpha * v[i] + (1 - alpha) * e[i - 1]``.
    """
    _positive_int(span, "span")
    _finite(values, "values")
    return _ema(values, span)


def _ema(values: Sequence[float | None], span: int) -> Out:
    """EMA tolerating leading ``None`` (seeded by the first ``span`` defined values)."""
    alpha = 2.0 / (span + 1.0)
    out: Out = [None] * len(values)
    start = next((i for i, v in enumerate(values) if v is not None), len(values))
    seed_end = start + span
    if seed_end > len(values):
        return out
    previous = math.fsum(values[start:seed_end]) / span  # type: ignore[arg-type]
    out[seed_end - 1] = previous
    for i in range(seed_end, len(values)):
        previous = alpha * values[i] + (1.0 - alpha) * previous  # type: ignore[operator]
        out[i] = previous
    return out


def wma(values: Series, window: int) -> Out:
    """Linearly weighted moving average; the newest value has weight ``window``."""
    _positive_int(window, "window")
    _finite(values, "values")
    denominator = window * (window + 1) / 2.0
    out: Out = [None] * len(values)
    for i in range(window - 1, len(values)):
        chunk = values[i - window + 1 : i + 1]
        out[i] = math.fsum(w * v for w, v in enumerate(chunk, 1)) / denominator
    return out


# --------------------------------------------------------------------------- dispersion


def _std(chunk: Series, ddof: int) -> float:
    mean = math.fsum(chunk) / len(chunk)
    return math.sqrt(math.fsum((x - mean) ** 2 for x in chunk) / (len(chunk) - ddof))


def _check_ddof(window: int, ddof: int) -> None:
    _nonneg_int(ddof, "ddof")
    if window <= ddof:
        raise ValueError(f"window must exceed ddof ({window} <= {ddof})")


def rolling_std(values: Series, window: int, ddof: int = 1) -> Out:
    """Trailing standard deviation (sample, ``ddof=1``, by default)."""
    _positive_int(window, "window")
    _check_ddof(window, ddof)
    _finite(values, "values")
    out: Out = [None] * len(values)
    for i in range(window - 1, len(values)):
        out[i] = _std(values[i - window + 1 : i + 1], ddof)
    return out


def rolling_zscore(values: Series, window: int, ddof: int = 1) -> Out:
    """``(v[i] - rolling mean) / rolling std``; ``None`` when the window is constant."""
    _positive_int(window, "window")
    _check_ddof(window, ddof)
    _finite(values, "values")
    out: Out = [None] * len(values)
    for i in range(window - 1, len(values)):
        chunk = values[i - window + 1 : i + 1]
        std = _std(chunk, ddof)
        if std > 0.0:
            out[i] = (values[i] - math.fsum(chunk) / window) / std
    return out


# --------------------------------------------------------------------------- oscillators


def rsi(values: Series, window: int = 14) -> Out:
    """Wilder's relative strength index in ``[0, 100]``; first value at index ``window``.

    Average gain/loss are seeded with the simple mean of the first ``window`` changes and then
    smoothed ``avg = (avg * (window - 1) + x) / window``.  A flat window gives 50.
    """
    _positive_int(window, "window")
    _finite(values, "values")
    out: Out = [None] * len(values)
    if len(values) <= window:
        return out
    changes = [b - a for a, b in zip(values, values[1:], strict=False)]
    gain = math.fsum(max(c, 0.0) for c in changes[:window]) / window
    loss = math.fsum(max(-c, 0.0) for c in changes[:window]) / window
    out[window] = _rsi_value(gain, loss)
    for i in range(window, len(changes)):
        change = changes[i]
        gain = (gain * (window - 1) + max(change, 0.0)) / window
        loss = (loss * (window - 1) + max(-change, 0.0)) / window
        out[i + 1] = _rsi_value(gain, loss)
    return out


def _rsi_value(gain: float, loss: float) -> float:
    if loss == 0.0:
        return 50.0 if gain == 0.0 else 100.0
    return 100.0 - 100.0 / (1.0 + gain / loss)


def macd(values: Series, fast: int = 12, slow: int = 26, signal: int = 9) -> tuple[Out, Out, Out]:
    """MACD line (``ema(fast) - ema(slow)``), its ``signal`` EMA and the histogram."""
    _positive_int(fast, "fast")
    _positive_int(slow, "slow")
    _positive_int(signal, "signal")
    if fast >= slow:
        raise ValueError("fast must be smaller than slow")
    _finite(values, "values")
    fast_ema, slow_ema = _ema(values, fast), _ema(values, slow)
    line: Out = [
        None if f is None or s is None else f - s for f, s in zip(fast_ema, slow_ema, strict=True)
    ]
    signal_line = _ema(line, signal)
    hist: Out = [
        None if m is None or s is None else m - s for m, s in zip(line, signal_line, strict=True)
    ]
    return line, signal_line, hist


def bollinger(values: Series, window: int = 20, num_std: float = 2.0) -> tuple[Out, Out, Out, Out]:
    """Bollinger bands ``(mid, upper, lower, percent_b)``; population std, as is conventional.

    ``percent_b = (v - lower) / (upper - lower)`` is ``None`` when the bands collapse.
    """
    _positive_int(window, "window")
    _positive_float(num_std, "num_std")
    _finite(values, "values")
    n = len(values)
    mid: Out = [None] * n
    upper: Out = [None] * n
    lower: Out = [None] * n
    pct_b: Out = [None] * n
    for i in range(window - 1, n):
        chunk = values[i - window + 1 : i + 1]
        mean = math.fsum(chunk) / window
        width = num_std * _std(chunk, 0)
        mid[i], upper[i], lower[i] = mean, mean + width, mean - width
        if width > 0.0:
            pct_b[i] = (values[i] - (mean - width)) / (2.0 * width)
    return mid, upper, lower, pct_b


def stochastic(
    high: Series, low: Series, close: Series, k_window: int = 14, d_window: int = 3
) -> tuple[Out, Out]:
    """Stochastic oscillator ``(%K, %D)``; %D is the SMA of %K.  Flat ranges give ``None``."""
    _positive_int(k_window, "k_window")
    _positive_int(d_window, "d_window")
    n = _same_length(high=high, low=low, close=close)
    _finite(high, "high")
    _finite(low, "low")
    _finite(close, "close")
    k: Out = [None] * n
    for i in range(k_window - 1, n):
        hh = max(high[i - k_window + 1 : i + 1])
        ll = min(low[i - k_window + 1 : i + 1])
        if hh > ll:
            k[i] = 100.0 * (close[i] - ll) / (hh - ll)
    d: Out = [None] * n
    for i in range(d_window - 1, n):
        chunk = k[i - d_window + 1 : i + 1]
        if None not in chunk:
            d[i] = math.fsum(chunk) / d_window  # type: ignore[arg-type]
    return k, d


# --------------------------------------------------------------------------- range / volume


def true_range(high: Series, low: Series, close: Series) -> list[float]:
    """Wilder true range; the first bar uses ``high - low``."""
    n = _same_length(high=high, low=low, close=close)
    _finite(high, "high")
    _finite(low, "low")
    _finite(close, "close")
    out = [high[i] - low[i] for i in range(n)]
    for i in range(1, n):
        out[i] = max(out[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))
    return out


def atr(high: Series, low: Series, close: Series, window: int = 14) -> Out:
    """Average true range with Wilder smoothing; first value at index ``window - 1``."""
    _positive_int(window, "window")
    tr = true_range(high, low, close)
    out: Out = [None] * len(tr)
    if len(tr) < window:
        return out
    previous = math.fsum(tr[:window]) / window
    out[window - 1] = previous
    for i in range(window, len(tr)):
        previous = (previous * (window - 1) + tr[i]) / window
        out[i] = previous
    return out


def obv(close: Series, volume: Series) -> list[float]:
    """On-balance volume: cumulative volume signed by the close-to-close direction (starts 0)."""
    n = _same_length(close=close, volume=volume)
    _finite(close, "close")
    _finite(volume, "volume")
    if any(v < 0.0 for v in volume):
        raise ValueError("volume must be non-negative")
    out = [0.0] * n
    for i in range(1, n):
        up, down = close[i] > close[i - 1], close[i] < close[i - 1]
        step = volume[i] if up else -volume[i] if down else 0.0
        out[i] = out[i - 1] + step
    return out


def vwap_rolling(close: Series, volume: Series, window: int) -> Out:
    """Trailing volume-weighted average price; ``None`` if the window has no volume."""
    _positive_int(window, "window")
    n = _same_length(close=close, volume=volume)
    _finite(close, "close")
    _finite(volume, "volume")
    if any(v < 0.0 for v in volume):
        raise ValueError("volume must be non-negative")
    out: Out = [None] * n
    for i in range(window - 1, n):
        lo = i - window + 1
        total = math.fsum(volume[lo : i + 1])
        if total > 0.0:
            pv = zip(close[lo : i + 1], volume[lo : i + 1], strict=True)
            out[i] = math.fsum(p * v for p, v in pv) / total
    return out


# --------------------------------------------------------------------------- trend / risk


def momentum(values: Series, lookback: int, skip: int = 0) -> Out:
    """``v[i - skip] / v[i - lookback] - 1`` (e.g. 12-1 momentum is ``lookback=252, skip=21``)."""
    _positive_int(lookback, "lookback")
    _nonneg_int(skip, "skip")
    if skip >= lookback:
        raise ValueError("skip must be smaller than lookback")
    _positive_prices(values, "values")
    return [
        values[i - skip] / values[i - lookback] - 1.0 if i >= lookback else None
        for i in range(len(values))
    ]


def realized_volatility(values: Series, window: int = 21, periods_per_year: int = 252) -> Out:
    """Annualized sample std of trailing log returns of prices (first value at ``window``)."""
    _positive_int(window, "window", 2)
    _positive_int(periods_per_year, "periods_per_year")
    rets = log_returns(values)[1:]
    out: Out = [None] * len(values)
    scale = math.sqrt(periods_per_year)
    for j in range(window - 1, len(rets)):
        out[j + 1] = _std(rets[j - window + 1 : j + 1], 1) * scale
    return out


def _check_ohlc_positive(**series: Series) -> int:
    n = _same_length(**series)
    for name, values in series.items():
        _positive_prices(values, name)
    return n


def parkinson_volatility(
    high: Series, low: Series, window: int = 21, periods_per_year: int = 252
) -> Out:
    """Parkinson high-low range estimator, annualized."""
    _positive_int(window, "window")
    _positive_int(periods_per_year, "periods_per_year")
    n = _check_ohlc_positive(high=high, low=low)
    terms = [math.log(high[i] / low[i]) ** 2 for i in range(n)]
    out: Out = [None] * n
    factor = periods_per_year / (4.0 * window * _LN2)
    for i in range(window - 1, n):
        out[i] = math.sqrt(factor * math.fsum(terms[i - window + 1 : i + 1]))
    return out


def garman_klass_volatility(
    open_: Series,
    high: Series,
    low: Series,
    close: Series,
    window: int = 21,
    periods_per_year: int = 252,
) -> Out:
    """Garman-Klass OHLC estimator, annualized (negative window variances clip to 0)."""
    _positive_int(window, "window")
    _positive_int(periods_per_year, "periods_per_year")
    n = _check_ohlc_positive(open_=open_, high=high, low=low, close=close)
    terms = [
        0.5 * math.log(high[i] / low[i]) ** 2
        - (2.0 * _LN2 - 1.0) * math.log(close[i] / open_[i]) ** 2
        for i in range(n)
    ]
    out: Out = [None] * n
    for i in range(window - 1, n):
        variance = math.fsum(terms[i - window + 1 : i + 1]) / window
        out[i] = math.sqrt(max(variance, 0.0) * periods_per_year)
    return out


def drawdown(values: Series) -> list[float | None]:
    """Fractional distance below the running peak (``<= 0``); the first value must be positive."""
    _finite(values, "values")
    return list(drawdown_series(values))


# --------------------------------------------------------------------------- pairwise


def _pairs(
    x: Sequence[float | None], y: Sequence[float | None], window: int, names: str
) -> Iterator[tuple[int, tuple[Sequence[float], Sequence[float]] | None]]:
    _positive_int(window, "window", 2)
    n = _same_length(**dict(zip(names.split(","), (x, y), strict=True)))
    for i in range(window - 1, n):
        xs, ys = x[i - window + 1 : i + 1], y[i - window + 1 : i + 1]
        if None in xs or None in ys:
            yield i, None
        else:
            yield i, (xs, ys)


def _moments(xs: Sequence[float], ys: Sequence[float]) -> tuple[float, float, float]:
    mx, my = math.fsum(xs) / len(xs), math.fsum(ys) / len(ys)
    sxx = math.fsum((a - mx) ** 2 for a in xs)
    syy = math.fsum((b - my) ** 2 for b in ys)
    sxy = math.fsum((a - mx) * (b - my) for a, b in zip(xs, ys, strict=True))
    return sxx, syy, sxy


def rolling_beta(
    returns_: Sequence[float | None], benchmark: Sequence[float | None], window: int
) -> Out:
    """Trailing OLS beta ``cov(r, b) / var(b)``; ``None`` if the benchmark window is constant."""
    out: Out = [None] * len(returns_)
    for i, pair in _pairs(returns_, benchmark, window, "returns,benchmark"):
        if pair is not None:
            sxx, _, sxy = _moments(pair[1], pair[0])
            if sxx > 0.0:
                out[i] = sxy / sxx
    return out


def rolling_correlation(x: Sequence[float | None], y: Sequence[float | None], window: int) -> Out:
    """Trailing Pearson correlation; ``None`` if either window is constant."""
    out: Out = [None] * len(x)
    for i, pair in _pairs(x, y, window, "x,y"):
        if pair is not None:
            sxx, syy, sxy = _moments(*pair)
            if sxx > 0.0 and syy > 0.0:
                out[i] = max(-1.0, min(1.0, sxy / math.sqrt(sxx * syy)))
    return out


def amihud_illiquidity(
    returns_: Sequence[float | None], dollar_volume: Series, window: int = 21
) -> Out:
    """Mean of ``|return| / dollar_volume`` over the window, skipping zero-volume bars.

    ``None`` when the window holds a ``None`` return or no bar with positive volume.
    """
    _positive_int(window, "window")
    n = _same_length(returns=returns_, dollar_volume=dollar_volume)
    _finite(dollar_volume, "dollar_volume")
    if any(v < 0.0 for v in dollar_volume):
        raise ValueError("dollar_volume must be non-negative")
    out: Out = [None] * n
    for i in range(window - 1, n):
        rs = returns_[i - window + 1 : i + 1]
        if None in rs:
            continue
        ratios = [
            abs(r) / v  # type: ignore[arg-type]
            for r, v in zip(rs, dollar_volume[i - window + 1 : i + 1], strict=True)
            if v > 0.0
        ]
        if ratios:
            out[i] = math.fsum(ratios) / len(ratios)
    return out


# ------------------------------------------------------------------ regime indicators
# Thin, causal wrappers around :mod:`vietquant.stats` so the panel can compute them.


def atr_pct(high: Series, low: Series, close: Series, window: int = 14) -> Out:
    """Average true range as a fraction of the close, ``ATR / close`` (scale-free volatility)."""
    return [
        None if a is None else a / c
        for a, c in zip(atr(high, low, close, window), close, strict=True)
    ]


def efficiency_ratio(close: Series, window: int = 20) -> Out:
    """Kaufman efficiency ratio in ``[0, 1]``: net move over path length of ``window`` bars."""
    _positive_prices(close, "close")
    return _stats_directional.efficiency_ratio(close, window)


def adx(high: Series, low: Series, close: Series, window: int = 14) -> Out:
    """Wilder's ADX line in ``[0, 100]`` (first value at index ``2 * window - 1``)."""
    return _stats_directional.adx(high, low, close, window)[0]


def variance_ratio(close: Series, q: int = 5, window: int = 120) -> Out:
    """Rolling Lo-MacKinlay variance ratio ``VR(q)`` of log returns over ``window`` bars."""
    _positive_prices(close, "close")
    return _stats_directional.variance_ratio(log_returns(close), q, window)


def hurst(close: Series, window: int = 100) -> Out:
    """Rolling R/S Hurst exponent of log returns (0.5 = random walk, ``> 0.5`` trending)."""
    _positive_prices(close, "close")
    return _stats_directional.rolling_hurst(log_returns(close), window)


def regression_slope(close: Series, window: int = 20) -> Out:
    """Trailing OLS slope of ``log(close)`` on time: average log return per bar."""
    _positive_prices(close, "close")
    return _stats_directional.rolling_regression([math.log(v) for v in close], window)[0]


def regression_r2(close: Series, window: int = 20) -> Out:
    """Trailing R² of ``log(close)`` regressed on time (``1`` = perfectly straight trend)."""
    _positive_prices(close, "close")
    return _stats_directional.rolling_regression([math.log(v) for v in close], window)[1]


def garch_vol(
    close: Series, refit_every: int = 252, min_obs: int = 250, periods_per_year: int = 252
) -> Out:
    """Annualized GARCH(1,1) volatility forecast for the *next* bar, fit only on the past.

    At each bar ``i >= min_obs`` the value is the one-step-ahead sigma given log returns up to
    ``i``, from a normal GARCH(1,1) fit on the **expanding window** ``0..i`` and refit every
    ``refit_every`` bars (warm-started).  Parameters never see data after the bar they are used
    at, so the series is causal.  A failed refit keeps the previous model.
    """
    _positive_prices(close, "close")
    _positive_int(refit_every, "refit_every")
    _positive_int(min_obs, "min_obs", 50)
    _positive_int(periods_per_year, "periods_per_year")
    n = len(close)
    rets = log_returns(close)[1:]  # rets[j] is the return realised at bar j + 1
    out: Out = [None] * n
    scale = math.sqrt(periods_per_year)
    model = None
    for start in range(min_obs, n, refit_every):
        try:
            model = _stats_volatility.fit_garch(rets[:start], start=model)
        except ValueError:
            if model is None:
                continue
        stop = min(start + refit_every, n)
        path = model.sigma_path(rets[: stop - 1])  # path[i] uses rets[:i], i.e. bars <= i
        for i in range(start, stop):
            out[i] = path[i] * scale
    return out
