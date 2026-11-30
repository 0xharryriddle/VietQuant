"""Realized variance, noise-robust integrated-variance and covariance estimators.

Everything is pure Python.  Prices passed to the estimators must be **log prices**; returns
are log-price differences.  All estimators work on one or several *continuous segments* (see
:func:`session_segments`): per-segment contributions are computed without ever differencing
across a gap (HOSE lunch break 11:30-13:00, auctions removed by the caller) and then summed.
Nothing here looks ahead: each function is a whole-sample statistic of the data it receives.

Units: with ``n`` returns spanning a horizon normalised to 1 (e.g. one trading day), variance
estimators are in squared log-return units of that horizon and quarticities (``IQ``) in its
square.  Only ratios such as ``TP/BV**2`` are scale free.

References
----------
* Barndorff-Nielsen & Shephard (2004), "Power and bipower variation ...", J. Financial
  Econometrics 2(1):1-37 (bipower, tripower, quad-power).
* Barndorff-Nielsen, Kinnebrock & Shephard (2010), "Measuring downside risk: realised
  semivariance", in *Volatility and Time Series Econometrics*, OUP (semivariances).
* Andersen, Dobrev & Schaumburg (2012), "Jump-robust volatility estimation using nearest
  neighbor truncation", J. Econometrics 169(1):75-93, doi:10.1016/j.jeconom.2012.01.011.
* Zhang, Mykland & Ait-Sahalia (2005), "A tale of two time scales", JASA 100:1394-1411,
  doi:10.1198/016214505000000169 (TSRV).
* Zhang (2006), "Efficient estimation of stochastic volatility using noisy observations: a
  multi-scale approach", Bernoulli 12(6):1019-1043, arXiv:math/0411397 (MSRV).
* Barndorff-Nielsen, Hansen, Lunde & Shephard (2008), "Designing realised kernels ...",
  Econometrica 76(6):1481-1536, doi:10.3982/ECTA6495; (2009) "Realised kernels in practice:
  trades and quotes", Econometrics J. 12(3):C1-C32 (Parzen kernel, jittering, bandwidth).
* Jacod, Li, Mykland, Podolskij & Vetter (2009), "Microstructure noise in the continuous
  case: the pre-averaging approach", Stoch. Proc. Appl. 119(7):2249-2276.
* Bandi & Russell (2008), "Microstructure noise, realized variance, and optimal sampling",
  Rev. Econ. Studies 75(2):339-369 (RV/2n noise variance); Oomen (2006) for the
  autocovariance estimator.
* Hayashi & Yoshida (2005), "On covariance estimation of non-synchronously observed
  diffusion processes", Bernoulli 11(2):359-379.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from vietquant.stats._validate import int_at_least

#: E|N(0,1)|, mu_1 = sqrt(2/pi)
MU1 = math.sqrt(2.0 / math.pi)
#: E|N(0,1)|^(4/3) = 2^(2/3) Gamma(7/6) / Gamma(1/2)
MU_4_3 = 2.0 ** (2.0 / 3.0) * math.gamma(7.0 / 6.0) / math.gamma(0.5)
#: Parzen-kernel bandwidth constant c* = (12^2 / 0.269)^(1/5) (BNHLS 2009)
PARZEN_C_STAR = (144.0 / 0.269) ** 0.2
#: Weights/constants of MinRV and MedRV (Andersen-Dobrev-Schaumburg 2012)
_MINRV_C = math.pi / (math.pi - 2.0)
_MEDRV_C = math.pi / (6.0 - 4.0 * math.sqrt(3.0) + math.pi)
_MINRQ_C = math.pi / (3.0 * math.pi - 8.0)
_MEDRQ_C = 3.0 * math.pi / (9.0 * math.pi + 72.0 - 52.0 * math.sqrt(3.0))


# --------------------------------------------------------------------------------------
# Data containers and segmentation
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Segment:
    """A continuously observed stretch: strictly increasing ``times`` (seconds) and ``prices``."""

    times: tuple[float, ...]
    prices: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.times) != len(self.prices):
            raise ValueError("times and prices must have equal length")


def session_segments(
    times: Sequence[float],
    prices: Sequence[float],
    gap_seconds: float,
    *,
    log: bool = False,
    min_points: int = 2,
) -> list[Segment]:
    """Split tick data into continuous segments wherever consecutive times differ by more than
    ``gap_seconds`` (strictly greater).

    For HOSE use ``gap_seconds`` below the 5 400 s lunch break (e.g. 600) after dropping the
    ATO/ATC auction prints; a stale-tick gap inside a session also splits.  ``times`` are in
    seconds and must be strictly increasing.  With ``log=True`` the stored prices are
    ``log(price)`` (the unit every estimator in this module expects).  Segments with fewer
    than ``min_points`` observations are dropped.  Backward-looking only: no look-ahead.
    """
    if len(times) != len(prices):
        raise ValueError("times and prices must have equal length")
    if not gap_seconds > 0 or not math.isfinite(gap_seconds):
        raise ValueError("gap_seconds must be positive and finite")
    int_at_least(min_points, "min_points", 1)
    t = _finite(times, "times")
    p = _finite(prices, "prices")
    for i in range(1, len(t)):
        if t[i] <= t[i - 1]:
            raise ValueError("times must be strictly increasing")
    if log:
        if any(v <= 0 for v in p):
            raise ValueError("prices must be positive when log=True")
        p = [math.log(v) for v in p]
    out: list[Segment] = []
    start = 0
    for i in range(1, len(t) + 1):
        if i == len(t) or t[i] - t[i - 1] > gap_seconds:
            if i - start >= min_points:
                out.append(Segment(tuple(t[start:i]), tuple(p[start:i])))
            start = i
    if not out:
        raise ValueError("no segment with at least min_points observations")
    return out


def segment_returns(prices: object) -> list[list[float]]:
    """Per-segment first differences of log prices (never across a segment boundary)."""
    return [[b - a for a, b in zip(s, s[1:], strict=False)] for s in _price_segments(prices)]


# --------------------------------------------------------------------------------------
# Input handling
# --------------------------------------------------------------------------------------


def _finite(values: Sequence[float], name: str) -> list[float]:
    out: list[float] = []
    for v in values:
        if v is None or isinstance(v, bool) or not math.isfinite(v):
            raise ValueError(f"{name} must contain only finite numbers")
        out.append(float(v))
    return out


def _is_number(v: object) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool)


def _segments(x: object, name: str, *, allow_segment: bool) -> list[list[float]]:
    if isinstance(x, Segment):
        if not allow_segment:
            raise ValueError(f"{name} are returns; pass segment_returns(...) instead of a Segment")
        return [_finite(x.prices, name)]
    if not isinstance(x, Sequence) or len(x) == 0:
        raise ValueError(f"{name} must be a non-empty sequence")
    if _is_number(x[0]):
        return [_finite(x, name)]  # type: ignore[arg-type]
    out: list[list[float]] = []
    for s in x:
        if isinstance(s, Segment):
            if not allow_segment:
                raise ValueError(f"{name} are returns; pass segment_returns(...)")
            out.append(_finite(s.prices, name))
        else:
            out.append(_finite(s, name))
    return out


def _price_segments(x: object) -> list[list[float]]:
    return _segments(x, "prices", allow_segment=True)


def _return_segments(x: object) -> list[list[float]]:
    return _segments(x, "returns", allow_segment=False)


def _count(rs: list[list[float]]) -> int:
    n = sum(len(s) for s in rs)
    if n == 0:
        raise ValueError("no returns")
    return n


def _price_returns(x: object, minimum: int = 2) -> list[list[float]]:
    segs = _price_segments(x)
    for i, s in enumerate(segs):
        if len(s) < minimum + 1:
            raise ValueError(f"segment {i} has {len(s)} prices; need at least {minimum + 1}")
    return [[b - a for a, b in zip(s, s[1:], strict=False)] for s in segs]


def _same_shape(a: list[list[float]], b: list[list[float]]) -> None:
    if [len(s) for s in a] != [len(s) for s in b]:
        raise ValueError("x and y must have the same segment structure and lengths")


# --------------------------------------------------------------------------------------
# Return-based estimators
# --------------------------------------------------------------------------------------


def realized_variance(returns: object) -> float:
    """Realized variance ``sum r^2`` (squared log-return units), over all segments."""
    rs = _return_segments(returns)
    _count(rs)
    return sum(r * r for s in rs for r in s)


@dataclass(frozen=True)
class Semivariances:
    """Realized semivariances (BNKS 2010): ``positive + negative == RV``."""

    positive: float
    negative: float

    @property
    def total(self) -> float:
        return self.positive + self.negative

    @property
    def signed_jump_variation(self) -> float:
        """``RS+ - RS-`` (BNKS 2010): sign says whether upside or downside moves dominate."""
        return self.positive - self.negative


def realized_semivariances(returns: object) -> Semivariances:
    """Realized semivariances ``RS+ = sum r^2 1{r>0}``, ``RS- = sum r^2 1{r<0}``."""
    rs = _return_segments(returns)
    _count(rs)
    pos = sum(r * r for s in rs for r in s if r > 0)
    neg = sum(r * r for s in rs for r in s if r < 0)
    return Semivariances(pos, neg)


def _windowed(rs: list[list[float]], width: int) -> list[tuple[float, ...]]:
    out: list[tuple[float, ...]] = []
    for s in rs:
        for i in range(len(s) - width + 1):
            out.append(tuple(s[i : i + width]))
    return out


def bipower_variation(returns: object, *, small_sample: bool = True) -> float:
    """Bipower variation ``mu_1^-2 sum |r_i||r_{i-1}|`` (Barndorff-Nielsen & Shephard 2004).

    Robust to finite-activity jumps.  Adjacent pairs never straddle a segment gap.  With
    ``small_sample`` the sum is scaled by ``n / n_pairs`` (``= n/(n-1)`` for one segment).
    """
    rs = _return_segments(returns)
    n = _count(rs)
    total = 0.0
    pairs = 0
    for s in rs:
        a = [abs(v) for v in s]
        total += sum(x * y for x, y in zip(a, a[1:], strict=False))
        pairs += max(len(s) - 1, 0)
    if pairs == 0:
        raise ValueError("bipower variation needs a segment with at least 2 returns")
    scale = n / pairs if small_sample else 1.0
    return total * scale / (MU1 * MU1)


def tripower_quarticity(returns: object, *, small_sample: bool = True) -> float:
    """Tripower quarticity ``n mu_{4/3}^-3 sum |r_{i-2}|^{4/3}|r_{i-1}|^{4/3}|r_i|^{4/3}``.

    Estimates ``IQ = int sigma^4`` for a horizon normalised to 1 (``n`` = number of returns).
    """
    return _power_quarticity(returns, 3, 4.0 / 3.0, MU_4_3**-3, small_sample)


def quad_power_quarticity(returns: object, *, small_sample: bool = True) -> float:
    """Quad-power quarticity ``n mu_1^-4 sum |r_{i-3}||r_{i-2}||r_{i-1}||r_i|`` (``IQ``)."""
    return _power_quarticity(returns, 4, 1.0, MU1**-4, small_sample)


def _power_quarticity(
    returns: object, width: int, power: float, const: float, small_sample: bool
) -> float:
    rs = _return_segments(returns)
    n = _count(rs)
    total = 0.0
    used = 0
    for s in rs:
        a = [abs(v) ** power for v in s]
        for i in range(len(a) - width + 1):
            prod = 1.0
            for j in range(width):
                prod *= a[i + j]
            total += prod
            used += 1
    if used == 0:
        raise ValueError(f"need a segment with at least {width} returns")
    scale = n / used if small_sample else 1.0
    return n * const * scale * total


def realized_quarticity(returns: object) -> float:
    """Realized quarticity ``n/3 sum r^4`` (not jump robust, not noise robust)."""
    rs = _return_segments(returns)
    n = _count(rs)
    return n / 3.0 * sum(r**4 for s in rs for r in s)


def min_rv(returns: object, *, small_sample: bool = True) -> float:
    """MinRV ``pi/(pi-2) n/(n-1) sum min(|r_i|,|r_{i-1}|)^2`` (Andersen et al. 2012)."""
    rs = _return_segments(returns)
    n = _count(rs)
    total, pairs = 0.0, 0
    for s in rs:
        a = [abs(v) for v in s]
        total += sum(min(x, y) ** 2 for x, y in zip(a, a[1:], strict=False))
        pairs += max(len(s) - 1, 0)
    if pairs == 0:
        raise ValueError("MinRV needs a segment with at least 2 returns")
    return _MINRV_C * total * (n / pairs if small_sample else 1.0)


def med_rv(returns: object, *, small_sample: bool = True) -> float:
    """MedRV ``pi/(6-4sqrt3+pi) n/(n-2) sum med(|r_{i-1}|,|r_i|,|r_{i+1}|)^2`` (ADS 2012)."""
    rs = _return_segments(returns)
    n = _count(rs)
    total, used = 0.0, 0
    for s in rs:
        a = [abs(v) for v in s]
        for i in range(len(a) - 2):
            total += sorted(a[i : i + 3])[1] ** 2
            used += 1
    if used == 0:
        raise ValueError("MedRV needs a segment with at least 3 returns")
    return _MEDRV_C * total * (n / used if small_sample else 1.0)


def min_rq(returns: object, *, small_sample: bool = True) -> float:
    """MinRQ integrated-quarticity estimator ``pi n/(3pi-8) n/(n-1) sum min(|r_i|,|r_{i-1}|)^4``."""
    rs = _return_segments(returns)
    n = _count(rs)
    total, pairs = 0.0, 0
    for s in rs:
        a = [abs(v) for v in s]
        total += sum(min(x, y) ** 4 for x, y in zip(a, a[1:], strict=False))
        pairs += max(len(s) - 1, 0)
    if pairs == 0:
        raise ValueError("MinRQ needs a segment with at least 2 returns")
    return n * _MINRQ_C * total * (n / pairs if small_sample else 1.0)


def med_rq(returns: object, *, small_sample: bool = True) -> float:
    """MedRQ ``3 pi n/(9pi+72-52sqrt3) n/(n-2) sum med(|r_{i-1}|,|r_i|,|r_{i+1}|)^4`` (ADS 2012)."""
    rs = _return_segments(returns)
    n = _count(rs)
    total, used = 0.0, 0
    for s in rs:
        a = [abs(v) for v in s]
        for i in range(len(a) - 2):
            total += sorted(a[i : i + 3])[1] ** 4
            used += 1
    if used == 0:
        raise ValueError("MedRQ needs a segment with at least 3 returns")
    return n * _MEDRQ_C * total * (n / used if small_sample else 1.0)


def realized_covariance(x_returns: object, y_returns: object) -> float:
    """Realized covariance ``sum rx ry`` of two *synchronous* return series (same segments)."""
    xs, ys = _return_segments(x_returns), _return_segments(y_returns)
    _same_shape(xs, ys)
    _count(xs)
    return sum(a * b for sx, sy in zip(xs, ys, strict=True) for a, b in zip(sx, sy, strict=True))


def realized_correlation(x_returns: object, y_returns: object) -> float:
    """Realized correlation ``RC_xy / sqrt(RV_x RV_y)`` of synchronous returns."""
    xs, ys = _return_segments(x_returns), _return_segments(y_returns)
    _same_shape(xs, ys)
    vx = sum(r * r for s in xs for r in s)
    vy = sum(r * r for s in ys for r in s)
    if vx <= 0 or vy <= 0:
        raise ValueError("realized correlation undefined for a zero-variance series")
    return realized_covariance(xs, ys) / math.sqrt(vx * vy)


# --------------------------------------------------------------------------------------
# Noise variance
# --------------------------------------------------------------------------------------


def noise_variance(returns: object, method: Literal["rv", "autocov"] = "rv") -> float:
    """Variance ``omega^2`` of additive i.i.d. microstructure noise from observed returns.

    * ``"rv"``: Bandi & Russell (2008) ``RV / (2n)``.  Upward biased by ``IV/(2n)`` and by
      any noise autocorrelation / jumps.
    * ``"autocov"``: ``-`` mean first-order return autocovariance (ZMA 2005, Oomen 2006);
      unbiased for i.i.d. noise but can be negative in finite samples (returned as is).
      Pairs never straddle segment gaps.
    """
    rs = _return_segments(returns)
    n = _count(rs)
    if method == "rv":
        return sum(r * r for s in rs for r in s) / (2.0 * n)
    if method == "autocov":
        total, pairs = 0.0, 0
        for s in rs:
            total += sum(a * b for a, b in zip(s, s[1:], strict=False))
            pairs += max(len(s) - 1, 0)
        if pairs == 0:
            raise ValueError("autocovariance needs a segment with at least 2 returns")
        return -total / pairs
    raise ValueError("method must be 'rv' or 'autocov'")


def _pilot_iq(price_returns: list[list[float]], prices: list[list[float]]) -> float:
    """Pilot ``int sigma^4``: quad-power quarticity on a sparse (~78 returns) grid."""
    n = _count(price_returns)
    step = max(1, n // 78)
    sparse = [[b - a for a, b in zip(s[::step], s[::step][1:], strict=False)] for s in prices]
    m = sum(len(s) for s in sparse)
    iq = None
    if m >= 4 and any(len(s) >= 4 for s in sparse):
        iq = quad_power_quarticity(sparse)
    elif m >= 1:
        iq = realized_quarticity(sparse)
    if iq is None or not iq > 0:
        raise ValueError("cannot form a positive pilot quarticity; supply iq explicitly")
    return iq


def _noise_and_iq(
    prices: list[list[float]],
    rets: list[list[float]],
    omega2: float | None,
    iq: float | None,
) -> tuple[float, float]:
    if omega2 is None:
        omega2 = noise_variance(rets, "rv")
    if iq is None:
        iq = _pilot_iq(rets, prices)
    if not (omega2 > 0 and math.isfinite(omega2)):
        raise ValueError("omega2 must be positive")
    if not (iq > 0 and math.isfinite(iq)):
        raise ValueError("iq must be positive")
    return omega2, iq


# --------------------------------------------------------------------------------------
# Two-scale and multi-scale realized variance
# --------------------------------------------------------------------------------------


def optimal_tsrv_scale(
    prices: object, *, omega2: float | None = None, iq: float | None = None
) -> int:
    """Optimal TSRV scale ``K* = round(c n^{2/3})``, ``c = (12 omega^4 / IQ)^{1/3}`` (ZMA 2005).

    ``omega2`` defaults to ``RV/(2n)``; ``iq`` (``int sigma^4``, horizon normalised to 1) to a
    quad-power quarticity on a ~78-return sparse grid.  ``K`` is at least 2.
    """
    segs = _price_segments(prices)
    rets = _price_returns(segs)
    n = _count(rets)
    w2, q = _noise_and_iq(segs, rets, omega2, iq)
    c = (12.0 * w2 * w2 / q) ** (1.0 / 3.0)
    return max(2, round(c * n ** (2.0 / 3.0)))


def tsrv(
    prices: object,
    k: int | None = None,
    *,
    adjust: Literal["exact", "zma"] = "exact",
    omega2: float | None = None,
    iq: float | None = None,
) -> float:
    """Two-scale realized variance (Zhang, Mykland & Ait-Sahalia 2005) of log ``prices``.

    Per segment with ``n`` returns, ``S_K = (1/K) sum_{j=K}^{n} (Y_j - Y_{j-K})^2`` is the
    K-scale (overlapping) average and ``S_1 = RV``.  ``adjust="exact"`` (default) uses the
    finite-sample unbiased combination ``(K Shat_K - RV)/(K-1)`` with
    ``Shat_K = S_K n/(n-K+1)`` (exactly unbiased for constant volatility and i.i.d. noise);
    ``adjust="zma"`` uses the paper's ``(S_K - (nbar/n) RV)/(1 - nbar/n)``,
    ``nbar = (n-K+1)/K``, which differs by a factor ``(n-K+1)/(n+1)``.
    ``k=None`` picks :func:`optimal_tsrv_scale`; ``k`` is capped at each segment's ``n``.
    Segments are summed; none is crossed.
    """
    segs = _price_segments(prices)
    rets = _price_returns(segs)
    if k is None:
        k = optimal_tsrv_scale(segs, omega2=omega2, iq=iq)
    int_at_least(k, "k", 2)
    if adjust not in ("exact", "zma"):
        raise ValueError("adjust must be 'exact' or 'zma'")
    total = 0.0
    for y, r in zip(segs, rets, strict=True):
        n = len(r)
        ks = min(k, n)
        if ks < 2:
            raise ValueError("each segment needs at least 2 returns for TSRV")
        rv = sum(v * v for v in r)
        sk = sum((b - a) ** 2 for a, b in zip(y, y[ks:], strict=False))
        if adjust == "exact":
            total += (ks * sk * n / ((n - ks + 1) * ks) - rv) / (ks - 1)
        else:
            nbar = (n - ks + 1) / ks
            total += (sk / ks - nbar / n * rv) / (1.0 - nbar / n)
    return total


def msrv_weights(m: int) -> list[float]:
    """Zhang (2006) optimal MSRV weights ``a_i = 6 i (2i - M - 1) / (M (M^2 - 1))``, ``i=1..M``.

    They satisfy ``sum a_i = 1`` and ``sum a_i / i = 0``.  ``M = 2`` gives ``(-1, 2)`` (TSRV).
    """
    int_at_least(m, "m", 2)
    return [6.0 * i * (2 * i - m - 1) / (m * (m * m - 1.0)) for i in range(1, m + 1)]


def optimal_msrv_scales(
    prices: object, *, omega2: float | None = None, iq: float | None = None
) -> int:
    """Number of MSRV scales ``M = max(2, ceil(3.5 xi sqrt(n)))``, ``xi^2 = omega^2/sqrt(IQ)``.

    The constant 3.5 is a plug-in calibrated to the oracle-tuned ``M = 8, 18, 38`` of a
    published simulation (omega = 2, 4, 8 bp, IV = 1.587e-4, n = 23 400; Risk Hub 2026);
    pass ``m`` to :func:`msrv` to override.
    """
    segs = _price_segments(prices)
    rets = _price_returns(segs)
    n = _count(rets)
    w2, q = _noise_and_iq(segs, rets, omega2, iq)
    xi = math.sqrt(w2 / math.sqrt(q))
    return max(2, math.ceil(3.5 * xi * math.sqrt(n)))


def msrv(
    prices: object,
    m: int | None = None,
    *,
    omega2: float | None = None,
    iq: float | None = None,
) -> float:
    """Multi-scale realized variance (Zhang 2006) of log ``prices``.

    ``sum_i a_i Shat_i`` with ``Shat_i = n/((n-i+1) i) sum_{j=i}^n (Y_j - Y_{j-i})^2`` and
    :func:`msrv_weights`; exactly unbiased for constant volatility and i.i.d. noise.
    ``m=None`` uses :func:`optimal_msrv_scales`.  ``m`` is capped at each segment's ``n``.
    """
    segs = _price_segments(prices)
    rets = _price_returns(segs)
    if m is None:
        m = optimal_msrv_scales(segs, omega2=omega2, iq=iq)
    int_at_least(m, "m", 2)
    total = 0.0
    cache: dict[int, list[float]] = {}
    for y, r in zip(segs, rets, strict=True):
        n = len(r)
        ms = min(m, n)
        if ms < 2:
            raise ValueError("each segment needs at least 2 returns for MSRV")
        w = cache.setdefault(ms, msrv_weights(ms))
        for i in range(1, ms + 1):
            si = sum((b - a) ** 2 for a, b in zip(y, y[i:], strict=False))
            total += w[i - 1] * si * n / ((n - i + 1) * i)
    return total


# --------------------------------------------------------------------------------------
# Realized kernel
# --------------------------------------------------------------------------------------


def parzen_kernel(x: float) -> float:
    """Parzen kernel: ``1-6x^2+6x^3`` on ``[0,1/2]``, ``2(1-x)^3`` on ``(1/2,1]``, else 0."""
    x = abs(x)
    if x <= 0.5:
        return 1.0 - 6.0 * x * x + 6.0 * x**3
    if x <= 1.0:
        return 2.0 * (1.0 - x) ** 3
    return 0.0


def realized_kernel_bandwidth(n: int, omega2: float, iq: float) -> int:
    """BNHLS (2009) Parzen bandwidth ``H* = ceil(c* xi^{4/5} n^{3/5})``, ``c* = 3.5134``.

    ``xi^2 = omega^2 / sqrt(IQ)`` with ``IQ = int sigma^4`` for a horizon normalised to 1.
    """
    int_at_least(n, "n", 1)
    if not (omega2 > 0 and iq > 0):
        raise ValueError("omega2 and iq must be positive")
    xi2 = omega2 / math.sqrt(iq)
    return max(1, math.ceil(PARZEN_C_STAR * xi2**0.4 * n**0.6))


def realized_kernel(
    prices: object,
    bandwidth: int | None = None,
    *,
    jitter: int = 2,
    omega2: float | None = None,
    iq: float | None = None,
) -> float:
    """Parzen realized kernel, non-flat-top, with end-point jittering (BNHLS 2008/2009).

    ``RK = g_0 + sum_{h=1}^{H} k(h/(H+1)) (g_h + g_{-h})`` on returns of log ``prices`` whose
    first and last ``jitter`` prices were replaced by their averages (``jitter=1`` disables
    this).  The Parzen weights keep ``RK >= 0``.  ``bandwidth=None`` uses
    :func:`realized_kernel_bandwidth` (``n`` = total returns).  Autocovariances ``g_h`` are
    computed within each segment only; ``H`` is capped at ``n_segment - 1``.
    """
    segs = _price_segments(prices)
    int_at_least(jitter, "jitter", 1)
    raw_rets = _price_returns(segs)
    n = _count(raw_rets)
    if bandwidth is None:
        w2, q = _noise_and_iq(segs, raw_rets, omega2, iq)
        bandwidth = realized_kernel_bandwidth(n, w2, q)
    int_at_least(bandwidth, "bandwidth", 1)
    total = 0.0
    for y in segs:
        if len(y) < 2 * jitter:
            raise ValueError("segment too short for the requested jitter")
        z = list(y)
        z[0] = sum(y[:jitter]) / jitter
        z[-1] = sum(y[-jitter:]) / jitter
        x = [b - a for a, b in zip(z, z[1:], strict=False)]
        hmax = min(bandwidth, len(x) - 1)
        total += sum(v * v for v in x)
        for h in range(1, hmax + 1):
            w = parzen_kernel(h / (bandwidth + 1.0))
            gh = sum(a * b for a, b in zip(x[h:], x, strict=False))
            total += 2.0 * w * gh
    return total


# --------------------------------------------------------------------------------------
# Pre-averaging
# --------------------------------------------------------------------------------------


def preaveraging_variance(
    prices: object,
    window: int | None = None,
    *,
    theta: float = 0.5,
    omega2: float | None = None,
) -> float:
    """Pre-averaged integrated variance (Jacod, Li, Mykland, Podolskij & Vetter 2009).

    Pre-averaged returns ``rbar_i = sum_{j=1}^{k-1} g(j/k) r_{i+j}`` with ``g(x) = min(x, 1-x)``
    and ``k = ceil(theta sqrt(n))`` (``window`` overrides ``k``).  Per segment with ``n``
    returns::

        IV = n/((n-k+2) k psi2) sum rbar^2  -  psi1 n omega^2 / (k^2 psi2),

    where ``psi1 = k sum (g(j/k)-g((j-1)/k))^2 = 1`` and ``psi2 = k^-1 sum g(j/k)^2``.
    ``omega2`` defaults to ``RV/(2n)`` over all segments.  Can be slightly negative in small
    samples.  ``k`` is capped at each segment's ``n``.
    """
    segs = _price_segments(prices)
    rets = _price_returns(segs)
    n_all = _count(rets)
    if not theta > 0:
        raise ValueError("theta must be positive")
    if omega2 is None:
        omega2 = noise_variance(rets, "rv")
    elif omega2 < 0:
        raise ValueError("omega2 must be non-negative")
    k = window if window is not None else math.ceil(theta * math.sqrt(n_all))
    int_at_least(k, "window", 2)
    total = 0.0
    for r in rets:
        n = len(r)
        ks = min(k, n)
        if ks < 2:
            raise ValueError("each segment needs at least 2 returns for pre-averaging")
        g = [min(j / ks, 1.0 - j / ks) for j in range(ks + 1)]
        psi1 = ks * sum((g[j] - g[j - 1]) ** 2 for j in range(1, ks + 1))
        psi2 = sum(v * v for v in g[1:ks]) / ks
        gk = g[1:ks]
        acc = 0.0
        for i in range(n - ks + 2):
            s = 0.0
            for j, w in enumerate(gk):
                s += w * r[i + j]
            acc += s * s
        total += n / ((n - ks + 2) * ks * psi2) * acc - psi1 * n * omega2 / (ks * ks * psi2)
    return total


# --------------------------------------------------------------------------------------
# Signature plot
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SignaturePlot:
    """RV as a function of the sampling step (in observations): ``rv[i]`` is for ``steps[i]``."""

    steps: tuple[int, ...]
    rv: tuple[float, ...]
    n_returns: tuple[float, ...]


def signature_plot(prices: object, max_step: int) -> SignaturePlot:
    """Signature-plot data: subsampled RV every ``s`` observations, ``s = 1..max_step``.

    ``rv[s-1]`` averages the non-overlapping RV over the ``s`` possible starting offsets in
    each segment, then sums segments.  Under i.i.d. noise it decays like ``IV + 2 n omega^2/s``
    and flattens at the true IV.  ``n_returns`` is the average number of returns used.
    """
    segs = _price_segments(prices)
    int_at_least(max_step, "max_step", 1)
    steps, rvs, counts = [], [], []
    for s in range(1, max_step + 1):
        rv = 0.0
        cnt = 0.0
        for y in segs:
            if len(y) <= s:
                raise ValueError("segment shorter than the sampling step")
            for o in range(s):
                grid = y[o::s]
                rv += sum((b - a) ** 2 for a, b in zip(grid, grid[1:], strict=False)) / s
                cnt += (len(grid) - 1) / s
        steps.append(s)
        rvs.append(rv)
        counts.append(cnt)
    return SignaturePlot(tuple(steps), tuple(rvs), tuple(counts))


# --------------------------------------------------------------------------------------
# Asynchronous covariance
# --------------------------------------------------------------------------------------


def _intervals(x: Segment | Sequence[Segment], name: str) -> list[tuple[float, float, float]]:
    segs = [x] if isinstance(x, Segment) else list(x)
    if not segs or not all(isinstance(s, Segment) for s in segs):
        raise ValueError(f"{name} must be a Segment or a non-empty sequence of Segments")
    out: list[tuple[float, float, float]] = []
    for s in segs:
        t = _finite(s.times, f"{name}.times")
        p = _finite(s.prices, f"{name}.prices")
        for i in range(1, len(t)):
            if t[i] <= t[i - 1]:
                raise ValueError(f"{name}.times must be strictly increasing")
            out.append((t[i - 1], t[i], p[i] - p[i - 1]))
    out.sort()
    for a, b in zip(out, out[1:], strict=False):
        if b[0] < a[1]:
            raise ValueError(f"{name} segments overlap in time")
    return out


def hayashi_yoshida(x: Segment | Sequence[Segment], y: Segment | Sequence[Segment]) -> float:
    """Hayashi-Yoshida (2005) covariance of two asynchronously observed log-price series.

    ``sum_{i,j} dX_i dY_j 1{(t_{i-1},t_i) overlaps (s_{j-1},s_j)}`` over all pairs of
    observation intervals; O(n+m) two-pointer sweep.  Intervals never cross a segment gap
    (each asset may have its own segmentation), so lunch-break and auction gaps drop out.
    Unbiased for the integrated covariance under independent sampling, no Epps decay; not
    PSD as a matrix.  Noise is not corrected.
    """
    a = _intervals(x, "x")
    b = _intervals(y, "y")
    total = 0.0
    j0 = 0
    for s, e, r in a:
        while j0 < len(b) and b[j0][1] <= s:
            j0 += 1
        j = j0
        while j < len(b) and b[j][0] < e:
            total += r * b[j][2]
            j += 1
    return total


def hayashi_yoshida_correlation(
    x: Segment | Sequence[Segment], y: Segment | Sequence[Segment]
) -> float:
    """HY covariance divided by ``sqrt(RV_x RV_y)`` computed from each asset's own ticks."""
    vx = sum(r * r for _, _, r in _intervals(x, "x"))
    vy = sum(r * r for _, _, r in _intervals(y, "y"))
    if vx <= 0 or vy <= 0:
        raise ValueError("correlation undefined for a zero-variance series")
    return hayashi_yoshida(x, y) / math.sqrt(vx * vy)


def previous_tick_covariance(
    x: Segment | Sequence[Segment],
    y: Segment | Sequence[Segment],
    step: float,
    windows: Sequence[tuple[float, float]] | None = None,
) -> float:
    """Realized covariance of previous-tick-sampled returns on a ``step``-second grid.

    The grid starts at each window start; the price at a grid time is the last observation at
    or before it.  The Epps-effect benchmark for :func:`hayashi_yoshida`: it shrinks toward
    zero as ``step`` falls below the trading intervals.  ``windows`` (list of
    ``(start, end)`` seconds) defaults to the common time range and is required when either
    input has several segments.  Grid points before both assets have a tick inside the window
    (at or after its start) are skipped, so a previous segment's last tick is never used; a
    window with fewer than two usable grid points raises.  Grid returns never cross a window
    boundary.
    """
    if not step > 0:
        raise ValueError("step must be positive")

    def flat(v: Segment | Sequence[Segment]) -> tuple[list[float], list[float]]:
        segs = [v] if isinstance(v, Segment) else list(v)
        return [t for s in segs for t in s.times], [p for s in segs for p in s.prices]

    tx, px = flat(x)
    ty, py = flat(y)
    n_segs = 1 if isinstance(x, Segment) else len(list(x))
    m_segs = 1 if isinstance(y, Segment) else len(list(y))
    if windows is None:
        if n_segs != 1 or m_segs != 1:
            raise ValueError("windows is required when an input has several segments")
        windows = [(max(tx[0], ty[0]), min(tx[-1], ty[-1]))]
    total = 0.0
    for w0, w1 in windows:
        if not w1 > w0:
            raise ValueError("window end must exceed its start")
        prev_x = prev_y = None
        usable = 0
        g = 0
        while w0 + g * step <= w1 + 1e-12:
            t = w0 + g * step
            g += 1
            ix, iy = bisect_right(tx, t) - 1, bisect_right(ty, t) - 1
            if ix < 0 or iy < 0 or tx[ix] < w0 or ty[iy] < w0:
                continue  # an asset has no tick inside the window yet: skip this grid point
            cx, cy = px[ix], py[iy]
            if prev_x is not None:
                total += (cx - prev_x) * (cy - prev_y)  # type: ignore[operator]
            prev_x, prev_y = cx, cy
            usable += 1
        if usable < 2:
            raise ValueError(
                f"window ({w0}, {w1}) has fewer than two grid points at which both assets have "
                "a tick inside the window"
            )
    return total
