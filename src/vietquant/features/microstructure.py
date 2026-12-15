"""Bar-based market-microstructure features (López de Prado, AFML ch. 19; Corwin-Schultz 2012).

For markets where only OHLCV bars exist (HOSE/HNX/UPCoM daily data) these proxies stand in for
quotes and trade tapes:

* generation 1 -- spread and volatility from prices: :func:`tick_rule`, :func:`roll_spread`,
  :func:`roll_impact`, :func:`corwin_schultz`, :func:`becker_parkinson_vol`;
* generation 2 -- price-impact coefficients (lambdas) from rolling regressions on bars:
  :func:`kyle_lambda_bars`, :func:`amihud_lambda`, :func:`hasbrouck_lambda`;
* generation 3 -- flow toxicity: :func:`vpin` with bulk-volume classification
  (:func:`volume_buckets` exposes the buckets).

Conventions: every function takes plain sequences and returns a list aligned to its input
(``None`` where undefined, such as warm-up).  Rolling statistics at index ``t`` use bars up to and
including ``t`` only.  ``lock_mask`` (optional, one bool per bar) marks bars locked at the price
limit (floor/ceiling, no real two-sided trading): High and Low of such bars carry no spread
information and would corrupt the Corwin-Schultz/Becker-Parkinson estimators, so every pair that
touches a masked bar is skipped.  Standard library only.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

from vietquant.stats.distributions import normal_cdf

Out = list[float | None]

_K = 3.0 - 2.0 * math.sqrt(2.0)
_K2 = math.sqrt(8.0 / math.pi)


# --------------------------------------------------------------------------- validation


def _int(value: object, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def _floats(values: Sequence[float], name: str, *, positive: bool = False) -> list[float]:
    out = []
    for v in values:
        if v is None or isinstance(v, bool) or not math.isfinite(v):
            raise ValueError(f"{name} must contain only finite numbers")
        if positive and not v > 0:
            raise ValueError(f"{name} must be positive")
        out.append(float(v))
    return out


def _same(**series: Sequence[object]) -> int:
    lengths = {k: len(v) for k, v in series.items()}
    if len(set(lengths.values())) > 1:
        raise ValueError(
            "series must have equal length ("
            + ", ".join(f"{k}={v}" for k, v in lengths.items())
            + ")"
        )
    return next(iter(lengths.values()))


def _mask(lock_mask: Sequence[bool] | None, n: int) -> list[bool]:
    if lock_mask is None:
        return [False] * n
    if len(lock_mask) != n:
        raise ValueError(f"lock_mask has {len(lock_mask)} entries for {n} bars")
    return [bool(m) for m in lock_mask]


# --------------------------------------------------------------------------- generation 1


def tick_rule(prices: Sequence[float]) -> list[int]:
    """Trade-direction proxy: +1 on an up-tick, -1 on a down-tick, unchanged price repeats the
    previous sign; the first bar (no previous price) and a flat start are 0 (unknown)."""
    p = _floats(prices, "prices")
    out, last = [], 0
    for i, v in enumerate(p):
        if i > 0:
            if v > p[i - 1]:
                last = 1
            elif v < p[i - 1]:
                last = -1
        out.append(last)
    return out


def signed_volume(close: Sequence[float], volume: Sequence[float]) -> list[float]:
    """``tick_rule(close) * volume``: bar order flow under the tick rule."""
    _same(close=close, volume=volume)
    vol = _floats(volume, "volume")
    return [b * v for b, v in zip(tick_rule(close), vol, strict=True)]


def roll_spread(close: Sequence[float], window: int = 20, *, floor_zero: bool = True) -> Out:
    """Roll (1984) effective-spread estimator ``2 sqrt(-cov(dp_t, dp_{t-1}))``.

    The covariance is the sample covariance of consecutive price changes over the last
    ``window`` changes (so ``window - 1`` pairs, ``window >= 3``).  Under a bid-ask bounce with
    half-spread ``c`` it equals ``-c^2``, so the result is the full spread ``2 c`` in price
    units.  A non-negative covariance has no Roll solution: it yields ``0.0`` (``floor_zero``)
    or ``None``.  Use log prices for a relative spread.
    """
    _int(window, "window", 3)
    p = _floats(close, "close")
    n = len(p)
    out: Out = [None] * n
    dp = [p[i] - p[i - 1] for i in range(1, n)]
    m = window - 1  # pairs per window
    for t in range(window, n):
        # changes dp[t-window .. t-1]  <->  prices t-window .. t
        seg = dp[t - window : t]
        a, b = seg[1:], seg[:-1]
        ma, mb = math.fsum(a) / m, math.fsum(b) / m
        cov = math.fsum((x - ma) * (y - mb) for x, y in zip(a, b, strict=True)) / (m - 1)
        out[t] = 2.0 * math.sqrt(-cov) if cov < 0 else (0.0 if floor_zero else None)
    return out


def roll_impact(close: Sequence[float], dollar_volume: Sequence[float], window: int = 20) -> Out:
    """Roll spread per unit of dollar volume (AFML 19.3.1): ``roll_spread / mean(dollar_volume)``.

    The mean dollar volume covers the same ``window`` bars as the spread; ``None`` where the
    spread is undefined or the mean volume is not positive.
    """
    _same(close=close, dollar_volume=dollar_volume)
    dv = _floats(dollar_volume, "dollar_volume")
    spread = roll_spread(close, window)
    out: Out = [None] * len(dv)
    for t, s in enumerate(spread):
        if s is None:
            continue
        mean = math.fsum(dv[t - window + 1 : t + 1]) / window
        out[t] = s / mean if mean > 0 else None
    return out


def _hl_pairs(
    high: Sequence[float], low: Sequence[float], lock_mask: Sequence[bool] | None
) -> tuple[list[float | None], list[float | None]]:
    """Corwin-Schultz ``beta`` and ``gamma`` for every pair ``(t-1, t)`` (``None`` if skipped)."""
    n = _same(high=high, low=low)
    h, lo = _floats(high, "high", positive=True), _floats(low, "low", positive=True)
    locked = _mask(lock_mask, n)
    for i in range(n):
        if h[i] < lo[i]:
            raise ValueError(f"high < low at bar {i}")
    beta: list[float | None] = [None] * n
    gamma: list[float | None] = [None] * n
    for t in range(1, n):
        if locked[t] or locked[t - 1]:
            continue
        beta[t] = math.log(h[t] / lo[t]) ** 2 + math.log(h[t - 1] / lo[t - 1]) ** 2
        gamma[t] = math.log(max(h[t], h[t - 1]) / min(lo[t], lo[t - 1])) ** 2
    return beta, gamma


def _cs_alpha(beta: float, gamma: float) -> float:
    return (math.sqrt(2.0 * beta) - math.sqrt(beta)) / _K - math.sqrt(gamma / _K)


def corwin_schultz(
    high: Sequence[float],
    low: Sequence[float],
    window: int = 1,
    *,
    lock_mask: Sequence[bool] | None = None,
    floor_zero: bool = True,
) -> Out:
    """Corwin-Schultz (2012) relative bid-ask spread from daily High/Low.

    For each pair of adjacent bars, with ``beta = sum_{j<2} ln(H_{t-j}/L_{t-j})^2`` and
    ``gamma = ln(max H / min L)^2`` over the pair,
    ``alpha = (sqrt(2 beta) - sqrt(beta)) / (3 - 2 sqrt 2) - sqrt(gamma / (3 - 2 sqrt 2))`` and
    ``S = 2 (e^alpha - 1) / (1 + e^alpha)``.  Negative estimates are set to 0 (``floor_zero``).
    ``window > 1`` averages the pair estimates of the last ``window`` bars (skipped pairs are
    ignored; ``None`` if all are).  With constant ``H = m + s/2``, ``L = m - s/2`` the estimate
    is exactly ``s / m``.  Pairs touching a ``lock_mask`` bar are skipped.
    """
    _int(window, "window", 1)
    beta, gamma = _hl_pairs(high, low, lock_mask)
    pair: Out = []
    for b, g in zip(beta, gamma, strict=True):
        if b is None or g is None:
            pair.append(None)
            continue
        a = _cs_alpha(b, g)
        s = 2.0 * math.expm1(a) / (1.0 + math.exp(a))
        pair.append(max(s, 0.0) if floor_zero else s)
    return _rolling_mean(pair, window)


def _rolling_mean(values: Sequence[float | None], window: int) -> Out:
    if window == 1:
        return list(values)
    out: Out = []
    for t in range(len(values)):
        seg = [v for v in values[max(0, t - window + 1) : t + 1] if v is not None]
        out.append(math.fsum(seg) / len(seg) if seg else None)
    return out


def becker_parkinson_vol(
    high: Sequence[float],
    low: Sequence[float],
    window: int = 20,
    *,
    lock_mask: Sequence[bool] | None = None,
) -> Out:
    """Becker-Parkinson (Corwin-Schultz 2012, eq. 18) per-bar volatility from High/Low.

    ``sigma = (2^{-1/2} - 1) sqrt(beta) / (k2 c) + sqrt(gamma / (k2^2 c))`` with
    ``c = 3 - 2 sqrt 2``, ``k2 = sqrt(8/pi)``, where ``beta`` and ``gamma`` are averaged over
    the last ``window`` pairs of bars before the formula is applied.  It is purged of the
    bid-ask spread, so a constant-spread, zero-volatility series
    gives 0.  Returns the per-bar standard deviation of log price (floored at 0).
    Pairs touching a ``lock_mask`` bar are skipped.
    """
    _int(window, "window", 1)
    beta, gamma = _hl_pairs(high, low, lock_mask)
    bm, gm = _rolling_mean(beta, window), _rolling_mean(gamma, window)
    out: Out = []
    for b, g in zip(bm, gm, strict=True):
        if b is None or g is None:
            out.append(None)
            continue
        s = (2.0**-0.5 - 1.0) * math.sqrt(b) / (_K2 * _K) + math.sqrt(g / (_K2**2 * _K))
        out.append(max(s, 0.0))
    return out


# --------------------------------------------------------------------------- generation 2


_RESUM_RATIO = 1e3  # a popped square above 1000x the remaining sum triggers an exact rebuild


def _rolling_slope(
    y: Sequence[float | None], x: Sequence[float | None], window: int, *, intercept: bool
) -> Out:
    """Rolling OLS slope of ``y`` on ``x`` over the last ``window`` bars where both exist."""
    n = len(y)
    out: Out = [None] * n
    buf: deque[tuple[float, float]] = deque()
    sx = sy = sxx = sxy = 0.0
    updates = 0  # slides since the sums were last exact
    for t in range(n):
        yt, xt = y[t], x[t]
        if yt is None or xt is None:
            buf.clear()
            sx = sy = sxx = sxy = 0.0
            updates = 0
            continue
        buf.append((xt, yt))
        sx += xt
        sy += yt
        sxx += xt * xt
        sxy += xt * yt
        if len(buf) > window:
            ox, oy = buf.popleft()
            sx -= ox
            sy -= oy
            sxx -= ox * ox
            sxy -= ox * oy
            # Subtracting a value that dwarfs what is left leaves its rounding error (about
            # 1e-16 * ox^2) in the sums; rebuild them exactly from the window instead.  Smaller
            # errors add up over a long series, so the sums are also rebuilt once every
            # ``window`` slides (amortised O(1) a bar).
            updates += 1
            if updates >= window or (
                max(ox * ox, abs(ox * oy)) > _RESUM_RATIO * max(sxx, abs(sxy))
            ):
                updates = 0
                sx = math.fsum(p[0] for p in buf)
                sy = math.fsum(p[1] for p in buf)
                sxx = math.fsum(p[0] * p[0] for p in buf)
                sxy = math.fsum(p[0] * p[1] for p in buf)
        if len(buf) < window:
            continue
        if intercept:
            denom = sxx - sx * sx / window
            if denom > 1e-12 * max(sxx, 1e-300):
                out[t] = (sxy - sx * sy / window) / denom
        elif sxx > 1e-300:
            out[t] = sxy / sxx
    return out


def _changes(close: Sequence[float]) -> list[float | None]:
    p = _floats(close, "close", positive=True)
    return [None] + [p[i] - p[i - 1] for i in range(1, len(p))]


def kyle_lambda_bars(
    close: Sequence[float],
    signed_volume_: Sequence[float],
    window: int = 20,
    *,
    intercept: bool = False,
) -> Out:
    """Kyle's lambda on bars: rolling slope of ``close_t - close_{t-1}`` on signed volume.

    ``dp_t = lambda * b_t V_t + e_t`` over the last ``window`` bars (through the origin unless
    ``intercept``); ``signed_volume_`` is the bar's net order flow (see :func:`signed_volume`).
    Price change per unit of net flow; larger means a less liquid market.  ``None`` until
    ``window`` bars exist or where the flow has no variation.
    """
    _int(window, "window", 3)
    _same(close=close, signed_volume=signed_volume_)
    flow: list[float | None] = [None, *_floats(signed_volume_, "signed_volume")[1:]]
    return _rolling_slope(_changes(close), flow, window, intercept=intercept)


def amihud_lambda(
    close: Sequence[float],
    dollar_volume: Sequence[float],
    window: int = 20,
    *,
    intercept: bool = False,
) -> Out:
    """Amihud lambda by regression: rolling slope of ``|ln(p_t / p_{t-1})|`` on dollar volume.

    AFML 19.4.2; unlike the ratio-of-means ``features.amihud_illiquidity`` it is a regression
    slope over the last ``window`` bars (through the origin unless ``intercept``).
    """
    _int(window, "window", 3)
    _same(close=close, dollar_volume=dollar_volume)
    p = _floats(close, "close", positive=True)
    dv = _floats(dollar_volume, "dollar_volume")
    ret: list[float | None] = [None] + [abs(math.log(p[i] / p[i - 1])) for i in range(1, len(p))]
    vol: list[float | None] = [None, *dv[1:]]
    return _rolling_slope(ret, vol, window, intercept=intercept)


def hasbrouck_lambda(
    close: Sequence[float],
    dollar_volume: Sequence[float],
    window: int = 20,
    *,
    intercept: bool = False,
) -> Out:
    """Hasbrouck lambda: rolling slope of ``ln(p_t / p_{t-1})`` on ``b_t sqrt(dollar volume_t)``.

    AFML 19.4.3, with ``b_t`` from the tick rule (a bar whose sign is still unknown at the start
    of the series is skipped).  Square-root dollar volume reflects the concave price impact of
    large trades.
    """
    _int(window, "window", 3)
    _same(close=close, dollar_volume=dollar_volume)
    p = _floats(close, "close", positive=True)
    dv = _floats(dollar_volume, "dollar_volume")
    if any(v < 0 for v in dv):
        raise ValueError("dollar_volume must be non-negative")
    sign = tick_rule(p)
    ret: list[float | None] = [None] + [math.log(p[i] / p[i - 1]) for i in range(1, len(p))]
    flow: list[float | None] = [None] + [sign[i] * math.sqrt(dv[i]) for i in range(1, len(p))]
    return _rolling_slope(ret, flow, window, intercept=intercept)


# --------------------------------------------------------------------------- generation 3


@dataclass(frozen=True, slots=True)
class VolumeBucket:
    """A filled volume bucket: the bar index where it completed and its buy/sell volume."""

    bar: int
    buy: float
    sell: float

    @property
    def imbalance(self) -> float:
        return abs(self.buy - self.sell)


def _buy_fractions(
    close: Sequence[float], *, bvc: bool, sigma: float | None, sigma_window: int
) -> list[float | None]:
    """Fraction of each bar's volume classified as buyer-initiated (``None`` for bar 0)."""
    p = _floats(close, "close")
    n = len(p)
    dp = [p[i] - p[i - 1] for i in range(1, n)]
    out: list[float | None] = [None]
    if not bvc:
        signs = tick_rule(p)
        for i in range(1, n):
            out.append(0.5 if signs[i] == 0 else (1.0 if signs[i] > 0 else 0.0))
        return out
    for i in range(1, n):
        d = dp[i - 1]
        if sigma is not None:
            sd = sigma
        else:
            seg = dp[max(0, i - sigma_window) : i]
            if len(seg) < 2:
                out.append(0.5)
                continue
            mean = math.fsum(seg) / len(seg)
            sd = math.sqrt(math.fsum((v - mean) ** 2 for v in seg) / (len(seg) - 1))
        if sd == 0.0:
            out.append(0.5 if d == 0 else (1.0 if d > 0 else 0.0))
        else:
            out.append(normal_cdf(d / sd))
    return out


def volume_buckets(
    close: Sequence[float],
    volume: Sequence[float],
    bucket_volume: float,
    *,
    bvc: bool = True,
    sigma: float | None = None,
    sigma_window: int = 100,
) -> list[VolumeBucket]:
    """Fill equal-volume buckets with classified buy/sell volume (bar 0 has no price change).

    Bars are split across buckets pro rata (a bar bigger than a bucket completes several).
    With ``bvc`` (bulk-volume classification, Easley-Lopez de Prado-O'Hara) bar ``t`` is
    ``V_t * Phi(dp_t / sigma)`` buy volume; ``sigma`` is the fixed standard deviation of price
    changes, or, by default, that of the previous ``sigma_window`` changes (causal; the first
    two bars split 50/50).  Without ``bvc`` the tick rule assigns the whole bar to one side.
    """
    if not isinstance(bucket_volume, int | float) or isinstance(bucket_volume, bool):
        raise ValueError("bucket_volume must be a positive number")
    if not (bucket_volume > 0 and math.isfinite(bucket_volume)):
        raise ValueError("bucket_volume must be a positive number")
    _int(sigma_window, "sigma_window", 2)
    if sigma is not None and not (math.isfinite(sigma) and sigma >= 0):
        raise ValueError("sigma must be a non-negative number")
    _same(close=close, volume=volume)
    vol = _floats(volume, "volume")
    if any(v < 0 for v in vol):
        raise ValueError("volume must be non-negative")
    frac = _buy_fractions(close, bvc=bvc, sigma=sigma, sigma_window=sigma_window)
    buckets: list[VolumeBucket] = []
    buy = sell = 0.0
    filled = 0.0
    eps = 1e-12 * bucket_volume
    for t in range(1, len(vol)):
        f = frac[t]
        assert f is not None
        left = vol[t]
        while left > 0.0:
            take = min(bucket_volume - filled, left)
            buy += take * f
            sell += take * (1.0 - f)
            filled += take
            left -= take
            if bucket_volume - filled <= eps:
                buckets.append(VolumeBucket(t, buy, sell))
                buy = sell = filled = 0.0
    return buckets


def vpin(
    close: Sequence[float],
    volume: Sequence[float],
    bucket_volume: float,
    window: int = 50,
    *,
    bvc: bool = True,
    sigma: float | None = None,
    sigma_window: int = 100,
) -> Out:
    """Volume-synchronised probability of informed trading (Easley, Lopez de Prado, O'Hara).

    ``VPIN = sum_{last window buckets} |V_buy - V_sell| / (window * bucket_volume)`` in ``[0, 1]``
    over equal-volume buckets (see :func:`volume_buckets` for the classification).  Returned per
    bar: the value after the latest bucket completed at or before that bar (so it is causal),
    ``None`` until ``window`` buckets exist.  Choose ``bucket_volume`` as a fraction of average
    daily volume (the paper uses 1/50); for daily bars a bar usually spans several buckets.
    """
    _int(window, "window", 1)
    buckets = volume_buckets(
        close, volume, bucket_volume, bvc=bvc, sigma=sigma, sigma_window=sigma_window
    )
    out: Out = [None] * len(close)
    by_bar: dict[int, float] = {}
    recent: deque[float] = deque(maxlen=window)
    for b in buckets:
        recent.append(b.imbalance)
        if len(recent) == window:
            by_bar[b.bar] = math.fsum(recent) / (window * bucket_volume)
    last: float | None = None
    for t in range(len(out)):
        if t in by_bar:
            last = by_bar[t]
        out[t] = last
    return out
