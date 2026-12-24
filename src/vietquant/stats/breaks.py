"""Structural-break and explosiveness tests (López de Prado, AFML ch. 17; Phillips-Shi-Yu).

* :func:`adf_statistic`, :func:`sadf`, :func:`bsadf`, :func:`gsadf`: the (supremum) augmented
  Dickey-Fuller family for explosive behaviour.  The statistic is the t-ratio of ``beta`` in
  ``dy_t = [deterministics] + beta y_{t-1} + sum_j phi_j dy_{t-j} + e_t``; large *positive*
  values mean explosive (bubble-like) dynamics.  ``sadf`` is the forward-expanding supremum of
  Phillips-Wu-Yu, ``bsadf`` the backward-supremum sequence at every end point and ``gsadf`` its
  supremum (Phillips-Shi-Yu).  Deterministics: ``"none"``, ``"constant"``, ``"trend"`` or
  ``"quadratic"``.  Every window regression is solved from prefix sums of the regressor
  cross-products, so a window costs ``O(p^3)`` regardless of its length (``O(n^2)`` windows).
* :func:`chow_dickey_fuller`: the Chow-type Dickey-Fuller test (supremum over break dates of the
  t-ratio of ``delta`` in ``dy_t = delta y_{t-1} 1[t > tau] + e_t``).
* :func:`cusum_ols`: Brown-Durbin-Evans CUSUM of recursive OLS residuals.
* :func:`chu_stinchcombe_white`: CUSUM test on levels (Chu-Stinchcombe-White).
* :func:`simulate_critical_values`, :func:`csw_critical_constant`: seeded Monte Carlo critical
  values under the unit-root null (standard-normal increments).  The statistics' null
  distributions depend on the sample size, window and lags, so simulate with the settings you
  use; the simulation cost grows with ``n_sim`` and, for ``gsadf``, roughly with ``n**2``.

Inputs are plain float sequences (use log prices for price series).  Standard library only.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from vietquant.stats._validate import finite_series, int_at_least, is_flat, open_unit

MODELS = ("none", "constant", "trend", "quadratic")
_TINY = 1e-300


@dataclass(frozen=True, slots=True)
class BreakTest:
    """A test statistic with its path.

    ``series[t]`` is the statistic at index ``t`` (``None`` where it is not defined);
    ``statistic`` is the supremum of the series and ``index`` where it is attained.  Compare
    ``statistic`` with :func:`simulate_critical_values` (explosive/break when above).
    """

    name: str
    statistic: float
    index: int
    series: tuple[float | None, ...]

    def rejects(self, critical_value: float) -> bool:
        """Whether the supremum exceeds ``critical_value``."""
        return self.statistic > critical_value


# --------------------------------------------------------------------------- small linear algebra


def _cholesky(a: list[list[float]]) -> list[list[float]] | None:
    n = len(a)
    low = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = a[i][j] - sum(low[i][k] * low[j][k] for k in range(j))
            if i == j:
                if not s > 1e-14 * (abs(a[i][i]) + 1e-300):
                    return None
                low[i][i] = math.sqrt(s)
            else:
                low[i][j] = s / low[j][j]
    return low


def _chol_solve(low: list[list[float]], b: Sequence[float]) -> list[float]:
    n = len(low)
    z = [0.0] * n
    for i in range(n):
        z[i] = (b[i] - sum(low[i][k] * z[k] for k in range(i))) / low[i][i]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (z[i] - sum(low[k][i] * x[k] for k in range(i + 1, n))) / low[i][i]
    return x


# --------------------------------------------------------------------------- ADF family


class _ADF:
    """Window ADF regressions from prefix sums of regressor cross-products."""

    def __init__(self, y: Sequence[float], lags: int, model: str) -> None:
        if model not in MODELS:
            raise ValueError(f"model must be one of {', '.join(MODELS)}, got {model!r}")
        int_at_least(lags, "lags", 0)
        values = finite_series(y, "y", minimum=lags + 8)
        n = len(values)
        # Without a constant the level matters, so only rescale; otherwise centre as well.
        mean = 0.0 if model == "none" else math.fsum(values) / n
        sd = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / n)
        if sd == 0.0 or is_flat(values):
            raise ValueError("y is constant")
        # Standardising (and scaling time to [-1, 1]) leaves the t-statistic unchanged but keeps
        # the prefix-sum cross-products well conditioned.
        z = [(v - mean) / sd for v in values]
        self.n, self.lags = n, lags
        n_det = {"none": 0, "constant": 1, "trend": 2, "quadratic": 3}[model]
        self.j = n_det  # index of the y_{t-1} coefficient
        self.p = n_det + 1 + lags
        dz = [0.0] + [z[t] - z[t - 1] for t in range(1, n)]
        rows: list[list[float]] = [[0.0] * (self.p + 1) for _ in range(n)]  # regressors | target
        for t in range(lags + 1, n):
            tau = 2.0 * t / (n - 1) - 1.0
            reg = [1.0, tau, tau * tau][:n_det]
            reg.append(z[t - 1])
            reg.extend(dz[t - i] for i in range(1, lags + 1))
            reg.append(dz[t])
            rows[t] = reg
        q = self.p + 1  # the last column is the target: cum[a][b] covers X'X, X'y and y'y
        self.cum = [[[0.0] * (n + 1) for _ in range(q)] for _ in range(q)]
        for a in range(q):
            for b in range(a, q):
                series = self.cum[a][b]
                acc = 0.0
                for t in range(n):
                    acc += rows[t][a] * rows[t][b]
                    series[t + 1] = acc

    def min_window(self) -> int:
        """Smallest window (observations) leaving at least one residual degree of freedom."""
        return self.lags + self.p + 2

    def stat(self, r1: int, r2: int) -> float | None:
        """ADF t-ratio on ``y[r1..r2]`` (``None`` if the regression is degenerate)."""
        t0, t1 = r1 + 1 + self.lags, r2 + 1
        m = t1 - t0
        p = self.p
        if m - p < 1:
            return None
        cum = self.cum
        a = [[cum[i][j][t1] - cum[i][j][t0] for j in range(i, p)] for i in range(p)]
        full = [[0.0] * p for _ in range(p)]
        for i in range(p):
            for j in range(i, p):
                full[i][j] = full[j][i] = a[i][j - i]
        b = [cum[i][p][t1] - cum[i][p][t0] for i in range(p)]
        yy = cum[p][p][t1] - cum[p][p][t0]
        low = _cholesky(full)
        if low is None:
            return None
        beta = _chol_solve(low, b)
        ssr = max(yy - sum(bi * xi for bi, xi in zip(b, beta, strict=True)), 0.0)
        e = [1.0 if i == self.j else 0.0 for i in range(p)]
        inv_jj = _chol_solve(low, e)[self.j]
        s2 = ssr / (m - p)
        if s2 <= _TINY:
            return math.copysign(math.inf, beta[self.j])
        return beta[self.j] / math.sqrt(s2 * inv_jj)


def _window(engine: _ADF, min_window: int | None) -> int:
    floor = engine.min_window()
    if min_window is None:
        # Phillips-Shi-Yu rule of thumb: r0 = 0.01 + 1.8 / sqrt(n) of the sample.
        return max(floor, int(engine.n * (0.01 + 1.8 / math.sqrt(engine.n))))
    int_at_least(min_window, "min_window", floor)
    if min_window > engine.n:
        raise ValueError(f"min_window={min_window} exceeds the {engine.n} observations")
    return min_window


def adf_statistic(y: Sequence[float], *, lags: int = 0, model: str = "constant") -> float:
    """Augmented Dickey-Fuller t-ratio of the whole series (right tail = explosive)."""
    engine = _ADF(y, lags, model)
    value = engine.stat(0, engine.n - 1)
    if value is None:
        raise ValueError("the ADF regression is degenerate for this series")
    return value


def _argmax(series: Sequence[float | None]) -> tuple[float, int]:
    best, where = -math.inf, -1
    for t, v in enumerate(series):
        if v is not None and v > best:
            best, where = v, t
    if where < 0:
        raise ValueError("no defined statistic; the series is too short or degenerate")
    return best, where


def sadf(
    y: Sequence[float],
    min_window: int | None = None,
    *,
    lags: int = 0,
    model: str = "constant",
) -> BreakTest:
    """Supremum ADF (Phillips-Wu-Yu): the largest ADF over forward-expanding windows.

    ``series[r2]`` is the ADF statistic of ``y[0..r2]`` for ``r2 >= min_window - 1``;
    ``min_window`` counts observations (default: the Phillips-Shi-Yu rule
    ``n * (0.01 + 1.8 / sqrt(n))``).  Uses the whole sample, so it is a retrospective test.
    """
    engine = _ADF(y, lags, model)
    w = _window(engine, min_window)
    series = [engine.stat(0, r2) if r2 >= w - 1 else None for r2 in range(engine.n)]
    best, where = _argmax(series)
    return BreakTest("sadf", best, where, tuple(series))


def bsadf(
    y: Sequence[float],
    min_window: int | None = None,
    *,
    lags: int = 0,
    model: str = "constant",
) -> list[float | None]:
    """Backward supremum ADF sequence: at each end ``r2`` the largest ADF over starts ``r1``.

    ``out[r2] = sup_{r1 <= r2 - min_window + 1} ADF(r1, r2)`` uses only ``y[:r2 + 1]``, so it is
    causal and can be monitored in real time (this is the series AFML calls SADF).  ``None``
    before ``min_window`` observations exist.
    """
    return list(_bsadf(_ADF(y, lags, model), min_window))


def _bsadf(engine: _ADF, min_window: int | None) -> list[float | None]:
    w = _window(engine, min_window)
    out: list[float | None] = [None] * engine.n
    for r2 in range(w - 1, engine.n):
        best: float | None = None
        for r1 in range(0, r2 - w + 2):
            v = engine.stat(r1, r2)
            if v is not None and (best is None or v > best):
                best = v
        out[r2] = best
    return out


def gsadf(
    y: Sequence[float],
    min_window: int | None = None,
    *,
    lags: int = 0,
    model: str = "constant",
) -> BreakTest:
    """Generalised SADF (Phillips-Shi-Yu): the supremum of :func:`bsadf` over end points.

    ``series`` is the BSADF sequence and ``index`` the end of the most explosive window.
    Detects (multiple) bubbles that SADF misses when a collapse follows the first episode.
    """
    series = _bsadf(_ADF(y, lags, model), min_window)
    best, where = _argmax(series)
    return BreakTest("gsadf", best, where, tuple(series))


# --------------------------------------------------------------------------- Chow-type DF


def chow_dickey_fuller(y: Sequence[float], t0_frac: float = 0.1) -> BreakTest:
    """Chow-type Dickey-Fuller test for a switch from a random walk to explosive growth.

    For each candidate date ``tau`` in ``[t0_frac * n, (1 - t0_frac) * n]`` regress
    ``dy_t = delta * y_{t-1} * 1[t > tau] + e_t`` (no constant: pass log prices) and take the
    t-ratio of ``delta``; the test statistic is the supremum over ``tau`` (``index`` = argmax).
    O(n) via suffix sums.
    """
    open_unit(t0_frac, "t0_frac")
    if t0_frac >= 0.5:
        raise ValueError("t0_frac must be below 0.5")
    values = finite_series(y, "y", minimum=10)
    n = len(values)
    dy = [values[t] - values[t - 1] for t in range(1, n)]  # row r <-> t = r + 1
    lag = values[:-1]
    m = len(dy)
    sxx = [0.0] * (m + 1)  # suffix sums over rows r..m-1
    sxy = [0.0] * (m + 1)
    for r in range(m - 1, -1, -1):
        sxx[r] = sxx[r + 1] + lag[r] * lag[r]
        sxy[r] = sxy[r + 1] + lag[r] * dy[r]
    syy = math.fsum(d * d for d in dy)
    lo, hi = int(t0_frac * n), int((1.0 - t0_frac) * n)
    series: list[float | None] = [None] * n
    for tau in range(max(lo, 1), min(hi, n - 2) + 1):
        r = tau  # rows with t > tau, i.e. r + 1 > tau
        a, b = sxx[r], sxy[r]
        if a <= 0.0:
            continue
        delta = b / a
        ssr = max(syy - delta * b, 0.0)
        s2 = ssr / (m - 1)
        series[tau] = math.copysign(math.inf, delta) if s2 <= _TINY else delta / math.sqrt(s2 / a)
    best, where = _argmax(series)
    return BreakTest("chow_dickey_fuller", best, where, tuple(series))


# --------------------------------------------------------------------------- CUSUM (BDE)

_BDE_A = {0.10: 0.850, 0.05: 0.948, 0.01: 1.143}


@dataclass(frozen=True, slots=True)
class CusumResult:
    """Brown-Durbin-Evans CUSUM of recursive residuals.

    ``cusum[j]`` and ``bound[j]`` belong to observation ``start + j``; the null of parameter
    stability is rejected when ``|cusum| > bound`` anywhere (``first_break`` = first such
    observation index, else ``None``).  ``recursive_residuals`` are the standardised one-step
    prediction errors.
    """

    start: int
    recursive_residuals: tuple[float, ...]
    cusum: tuple[float, ...]
    bound: tuple[float, ...]
    first_break: int | None

    @property
    def rejects(self) -> bool:
        return self.first_break is not None


def cusum_ols(
    y: Sequence[float],
    x: Sequence[float] | Sequence[Sequence[float]] | None = None,
    *,
    level: float = 0.05,
) -> CusumResult:
    """CUSUM test (Brown, Durbin and Evans 1975) of the stability of ``y = x b + e``.

    ``x`` is a regressor matrix (rows = observations), a single regressor column, or ``None``
    for an intercept only (a test for a mean shift).  Recursive residuals
    ``w_t = (y_t - x_t' b_{t-1}) / sqrt(1 + x_t' (X_{t-1}'X_{t-1})^-1 x_t)`` are cumulated and
    scaled by ``s = sqrt(sum(w^2) / (n - k))``; the 5% (10%, 1%) boundary is
    ``a * (sqrt(n-k) + 2 j / sqrt(n-k))`` with ``a = 0.948`` (0.850, 1.143).  The first ``k``
    observations seed the recursion and have no residual.
    """
    if level not in _BDE_A:
        raise ValueError(f"level must be one of {sorted(_BDE_A)}, got {level!r}")
    ys = finite_series(y, "y", minimum=3)
    n = len(ys)
    if x is None:
        rows = [[1.0] for _ in range(n)]
    else:
        rows = [[float(v)] if isinstance(v, int | float) else [float(u) for u in v] for v in x]  # type: ignore[union-attr]
        if len(rows) != n:
            raise ValueError(f"x has {len(rows)} rows for {n} observations")
        if len({len(r) for r in rows}) != 1:
            raise ValueError("x rows must all have the same length")
    k = len(rows[0])
    if n <= k + 1:
        raise ValueError(f"need more than {k + 1} observations for {k} regressors")
    for r in rows:
        if any(not math.isfinite(v) for v in r):
            raise ValueError("x must contain only finite numbers")
    gram = [
        [math.fsum(rows[t][i] * rows[t][j] for t in range(k)) for j in range(k)] for i in range(k)
    ]
    low = _cholesky(gram)
    if low is None:
        raise ValueError("the first k regressor rows are collinear; reorder or drop a column")
    p_mat = [_chol_solve(low, [1.0 if i == j else 0.0 for i in range(k)]) for j in range(k)]
    xy = [math.fsum(rows[t][i] * ys[t] for t in range(k)) for i in range(k)]
    beta = _chol_solve(low, xy)
    w: list[float] = []
    for t in range(k, n):
        xt = rows[t]
        px = [sum(p_mat[i][j] * xt[j] for j in range(k)) for i in range(k)]
        f = 1.0 + sum(xt[i] * px[i] for i in range(k))
        v = ys[t] - sum(xt[i] * beta[i] for i in range(k))
        w.append(v / math.sqrt(f))
        beta = [beta[i] + px[i] * v / f for i in range(k)]
        for i in range(k):
            for j in range(k):
                p_mat[i][j] -= px[i] * px[j] / f
    m = n - k
    s = math.sqrt(math.fsum(v * v for v in w) / m)
    if s == 0.0:
        raise ValueError("the regression fits exactly; CUSUM is undefined")
    cumulative, acc = [], 0.0
    for v in w:
        acc += v / s
        cumulative.append(acc)
    a = _BDE_A[level]
    bound = [a * (math.sqrt(m) + 2.0 * (j + 1) / math.sqrt(m)) for j in range(m)]
    first = next((k + j for j in range(m) if abs(cumulative[j]) > bound[j]), None)
    return CusumResult(k, tuple(w), tuple(cumulative), tuple(bound), first)


# --------------------------------------------------------------------------- CUSUM (CSW)

_CSW_C = (
    4.6  # AFML 17.4.2 value for a 5% test [unverified here]; csw_critical_constant simulates it
)


@dataclass(frozen=True, slots=True)
class CSWResult:
    """Chu-Stinchcombe-White CUSUM test on levels.

    ``upper[t]`` / ``lower[t]`` are the largest (smallest) of
    ``S_{n,t} / sqrt(c + ln(t - n))`` over start points ``n < t``, where
    ``S_{n,t} = (y_t - y_n) / (sigma_t sqrt(t - n))`` and
    ``sigma_t^2 = mean(dy_i^2, i <= t)``.  A value above 1 (``upper``) or below -1 (``lower``)
    is a break at ``t``: an upward (explosive) or downward departure from the random walk.
    ``first_break`` is the first ``t`` where either side crosses.
    """

    c_alpha: float
    upper: tuple[float | None, ...]
    lower: tuple[float | None, ...]
    first_break: int | None

    @property
    def rejects(self) -> bool:
        return self.first_break is not None


def _csw_ratios(y: Sequence[float], c: float) -> tuple[list[float | None], list[float | None]]:
    n = len(y)
    upper: list[float | None] = [None] * n
    lower: list[float | None] = [None] * n
    sq = 0.0
    root = [math.sqrt(c + math.log(d)) for d in range(1, n)]  # b(d), d = t - n
    isq = [1.0 / math.sqrt(d) for d in range(1, n)]
    for t in range(1, n):
        sq += (y[t] - y[t - 1]) ** 2
        sigma = math.sqrt(sq / t)
        if sigma == 0.0:
            continue
        hi, lo = -math.inf, math.inf
        yt = y[t]
        for s in range(t):
            d = t - s
            ratio = (yt - y[s]) * isq[d - 1] / (sigma * root[d - 1])
            if ratio > hi:
                hi = ratio
            if ratio < lo:
                lo = ratio
        upper[t], lower[t] = hi, lo
    return upper, lower


def chu_stinchcombe_white(y: Sequence[float], *, c_alpha: float) -> CSWResult:
    """Chu-Stinchcombe-White CUSUM test on levels (AFML 17.4.2); O(n^2).

    ``c_alpha`` sets the boundary ``sqrt(c_alpha + ln(t - n))``.  It has no default: the right
    constant depends on the sample length and the size, and the value quoted in the literature
    (4.6 for 5%) is not reproduced by our simulation, so calibrate with
    :func:`csw_critical_constant`.  Use log prices.
    """
    if not isinstance(c_alpha, int | float) or isinstance(c_alpha, bool) or not c_alpha > 0:
        raise ValueError("c_alpha must be positive")
    values = finite_series(y, "y", minimum=5)
    upper, lower = _csw_ratios(values, float(c_alpha))
    first = next(
        (
            t
            for t in range(len(values))
            if (upper[t] is not None and upper[t] > 1.0)  # type: ignore[operator]
            or (lower[t] is not None and lower[t] < -1.0)  # type: ignore[operator]
        ),
        None,
    )
    return CSWResult(float(c_alpha), tuple(upper), tuple(lower), first)


# --------------------------------------------------------------------------- simulation


def _quantile(sorted_values: Sequence[float], q: float) -> float:
    pos = q * (len(sorted_values) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (pos - lo) * (sorted_values[hi] - sorted_values[lo])


def _walk(n: int, rng: random.Random) -> list[float]:
    level, out = 0.0, []
    for _ in range(n):
        level += rng.gauss(0.0, 1.0)
        out.append(level)
    return out


def _levels(levels: Sequence[float]) -> list[float]:
    return [open_unit(q, "level") for q in levels]


def simulate_critical_values(
    test: str,
    n: int,
    *,
    min_window: int | None = None,
    lags: int = 0,
    model: str = "constant",
    t0_frac: float = 0.1,
    n_sim: int = 200,
    seed: int = 0,
    levels: Sequence[float] = (0.90, 0.95, 0.99),
) -> dict[float, float]:
    """Monte Carlo critical values of ``sadf``, ``gsadf`` or ``chow_df`` under a random walk.

    Simulates ``n_sim`` Gaussian random walks of length ``n`` (seeded), computes the test
    statistic of each and returns ``{level: quantile}``; reject when the statistic exceeds
    the value at your level.  ``min_window``, ``lags`` and ``model`` apply to the ADF tests,
    ``t0_frac`` to ``chow_df``.  Accuracy is limited by ``n_sim`` (the 99% value of 200 draws
    rests on the top two).
    """
    int_at_least(n, "n", 10)
    int_at_least(n_sim, "n_sim", 10)
    qs = _levels(levels)
    if test not in ("sadf", "gsadf", "chow_df"):
        raise ValueError("test must be 'sadf', 'gsadf' or 'chow_df'")
    rng = random.Random(seed)
    stats = []
    for _ in range(n_sim):
        path = _walk(n, rng)
        if test == "sadf":
            stats.append(sadf(path, min_window, lags=lags, model=model).statistic)
        elif test == "gsadf":
            stats.append(gsadf(path, min_window, lags=lags, model=model).statistic)
        else:
            stats.append(chow_dickey_fuller(path, t0_frac).statistic)
    stats.sort()
    return {q: _quantile(stats, q) for q in qs}


def csw_critical_constant(n: int, *, alpha: float = 0.05, n_sim: int = 200, seed: int = 0) -> float:
    """Simulated ``c_alpha`` for :func:`chu_stinchcombe_white` at size ``alpha`` for length ``n``.

    A path breaks when some ``S_{n,t}^2 - ln(t - n)`` exceeds ``c``; the returned constant is
    the ``1 - alpha`` quantile of that maximum over ``n_sim`` seeded random walks, so the test
    (either side) rejects about ``alpha`` of null paths.
    """
    int_at_least(n, "n", 10)
    int_at_least(n_sim, "n_sim", 10)
    open_unit(alpha, "alpha")
    rng = random.Random(seed)
    maxima = []
    for _ in range(n_sim):
        path = _walk(n, rng)
        sq, best = 0.0, -math.inf
        for t in range(1, n):
            sq += (path[t] - path[t - 1]) ** 2
            sigma2 = sq / t
            yt = path[t]
            for s in range(t):
                d = t - s
                value = (yt - path[s]) ** 2 / (sigma2 * d) - math.log(d)
                if value > best:
                    best = value
        maxima.append(best)
    maxima.sort()
    return _quantile(maxima, 1.0 - alpha)
