"""Financial turbulence and absorption ratio (Kritzman and Li 2010; Kritzman et al. 2011).

* :func:`mahalanobis_sq`: ``(x - mu)' Sigma^-1 (x - mu)``.
* :func:`turbulence`: Kritzman-Li turbulence of a cross-section of returns against the mean and
  covariance of the *previous* ``window`` observations (causal: the day being scored is not in
  its own reference sample, as in FinRL).  It is the squared Mahalanobis distance, so a
  ``chi-squared(N)`` variable under multivariate normality; its quantiles make a stress gate.
* :func:`absorption_ratio`: the share of total variance carried by the first
  ``fraction * N`` eigenvectors of the trailing return covariance; a high, rising value means
  assets move together (fragile, tightly coupled market).

Inputs are rows of returns (one list per date, one entry per asset).  Venues with price limits
clip daily returns (HOSE +-7%), which understates turbulence in a crash; compare with
unconstrained shadow returns where you can.  Standard library only; the matrix algebra is the
portfolio package's pure-Python code.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence

Out = list[float | None]


def _int(value: object, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def _rows(returns: Sequence[Sequence[float]]) -> list[list[float]]:
    rows = [[float(v) for v in r] for r in returns]
    if not rows:
        raise ValueError("returns must not be empty")
    width = len(rows[0])
    if width < 1 or any(len(r) != width for r in rows):
        raise ValueError("every row of returns must have the same, non-zero number of assets")
    if any(not math.isfinite(v) for r in rows for v in r):
        raise ValueError("returns must contain only finite numbers")
    return rows


def mahalanobis_sq(
    x: Sequence[float],
    mean: Sequence[float],
    cov: Sequence[Sequence[float]],
    *,
    ridge: float = 0.0,
) -> float:
    """Squared Mahalanobis distance ``(x - mean)' (cov + ridge * avg(diag) I)^-1 (x - mean)``.

    ``ridge >= 0`` shrinks towards a scaled identity for (nearly) singular covariances; with
    ``ridge = 0`` a singular ``cov`` raises ``ValueError``.
    """
    from vietquant.portfolio._linalg import LinAlgError, chol_solve, cholesky

    n = len(x)
    if len(mean) != n or len(cov) != n or any(len(r) != n for r in cov):
        raise ValueError("x, mean and cov must have matching dimensions")
    if not (isinstance(ridge, int | float) and math.isfinite(ridge) and ridge >= 0):
        raise ValueError("ridge must be a non-negative number")
    matrix = [list(map(float, r)) for r in cov]
    if ridge:
        bump = ridge * sum(matrix[i][i] for i in range(n)) / n
        for i in range(n):
            matrix[i][i] += bump
    d = [float(a) - float(b) for a, b in zip(x, mean, strict=True)]
    try:
        solved = chol_solve(cholesky(matrix), d)
    except LinAlgError:
        raise ValueError(
            "covariance is singular or not positive definite; pass ridge > 0"
        ) from None
    return sum(a * b for a, b in zip(d, solved, strict=True))


def _rolling_moments(
    rows: list[list[float]], window: int, min_periods: int, *, include_current: bool
) -> Iterator[tuple[int, list[float], list[list[float]]]]:
    """Yield ``(t, mean, sample covariance)`` of the trailing window at each ``t`` with enough
    history.  Running sums are recomputed exactly every ``window`` steps against drift."""
    n_assets = len(rows[0])
    s1 = [0.0] * n_assets
    s2 = [[0.0] * n_assets for _ in range(n_assets)]
    count = 0

    def bump(row: list[float], sign: float) -> None:
        for i in range(n_assets):
            ri = row[i] * sign
            s1[i] += ri
            s2i = s2[i]
            for j in range(i, n_assets):
                s2i[j] += ri * row[j]

    last = -1  # index of the last row inside the window
    for t in range(len(rows)):
        target = t if include_current else t - 1
        while last < target:
            last += 1
            bump(rows[last], 1.0)
            count += 1
            if count > window:
                bump(rows[last - window], -1.0)
                count -= 1
        if target >= 0 and target % window == 0 and count > 1:
            s1 = [0.0] * n_assets
            s2 = [[0.0] * n_assets for _ in range(n_assets)]
            for row in rows[last - count + 1 : last + 1]:
                bump(row, 1.0)
        if count < min_periods or count < 2:
            continue
        mean = [v / count for v in s1]
        cov = [[0.0] * n_assets for _ in range(n_assets)]
        for i in range(n_assets):
            for j in range(i, n_assets):
                cov[i][j] = cov[j][i] = (s2[i][j] - count * mean[i] * mean[j]) / (count - 1)
        yield t, mean, cov


def turbulence(
    returns: Sequence[Sequence[float]],
    window: int = 252,
    *,
    min_periods: int | None = None,
    ridge: float = 0.0,
) -> Out:
    """Kritzman-Li turbulence of each date against the previous ``window`` dates.

    ``out[t] = (r_t - mu)' Sigma^-1 (r_t - mu)`` with ``mu`` and ``Sigma`` (sample, ``ddof=1``)
    from rows ``t - window .. t - 1``; ``None`` until ``min_periods`` (default ``window``)
    earlier rows exist.  With more assets than observations the covariance is singular: pass
    ``ridge`` (see :func:`mahalanobis_sq`).
    """
    _int(window, "window", 2)
    rows = _rows(returns)
    need = window if min_periods is None else _int(min_periods, "min_periods", 2)
    if need > window:
        raise ValueError("min_periods cannot exceed window")
    out: Out = [None] * len(rows)
    for t, mean, cov in _rolling_moments(rows, window, need, include_current=False):
        out[t] = mahalanobis_sq(rows[t], mean, cov, ridge=ridge)
    return out


def absorption_ratio(
    returns: Sequence[Sequence[float]],
    window: int = 500,
    fraction: float = 0.2,
    *,
    n_components: int | None = None,
    standardize: bool = False,
    step: int = 1,
) -> Out:
    """Kritzman-Li-Page-Rigobon absorption ratio of the trailing ``window`` dates.

    ``AR_t = sum of the n largest eigenvalues / total variance`` of the sample covariance of rows
    ``t - window + 1 .. t`` (the current row included: it is a state measure, available at
    ``t``'s close), with ``n = n_components`` or ``max(1, round(fraction * N))``.
    ``standardize`` uses the correlation matrix.  Eigenvalues come from a pure-Python Jacobi
    solver, ``O(N^3)`` per evaluation: with ``step > 1`` it is evaluated every ``step`` bars and
    carried forward in between.  ``None`` until ``window`` rows exist.
    """
    from vietquant.portfolio._linalg import jacobi_eigh

    _int(window, "window", 2)
    _int(step, "step", 1)
    rows = _rows(returns)
    n_assets = len(rows[0])
    if n_components is None:
        if not (isinstance(fraction, int | float) and 0.0 < fraction <= 1.0):
            raise ValueError("fraction must be in (0, 1]")
        n_top = max(1, round(fraction * n_assets))
    else:
        n_top = _int(n_components, "n_components", 1)
    if n_top > n_assets:
        raise ValueError(f"n_components={n_top} exceeds the {n_assets} assets")
    out: Out = [None] * len(rows)
    last: float | None = None
    for t, _, cov in _rolling_moments(rows, window, window, include_current=True):
        if last is None or (t - window + 1) % step == 0:
            if standardize:
                sd = [math.sqrt(cov[i][i]) for i in range(n_assets)]
                if any(s == 0.0 for s in sd):
                    raise ValueError("a constant asset has no correlation; cannot standardize")
                cov = [
                    [cov[i][j] / (sd[i] * sd[j]) for j in range(n_assets)] for i in range(n_assets)
                ]
            total = sum(cov[i][i] for i in range(n_assets))
            if total <= 0.0:
                last = None
            else:
                values, _ = jacobi_eigh(cov)
                last = max(0.0, min(1.0, sum(values[-n_top:]) / total))
        out[t] = last
    return out
