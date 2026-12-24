"""Autocorrelation tools: ACF, PACF, Ljung-Box and a Bartlett-band ACF table.

These are *diagnostics over a whole sample* (they use every observation), not decision
signals.  The classic regime-research use is to compare ``acf(returns)`` (≈ 0: direction is
hard to predict) with ``acf(abs(returns))`` (large and slowly decaying: volatility clusters).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from vietquant.stats._validate import (
    finite_series,
    int_at_least,
    is_flat,
    open_unit,
    table_from_tuples,
)
from vietquant.stats.distributions import chi2_sf, normal_ppf
from vietquant.tables import Table


def acf(x: Sequence[float], nlags: int) -> list[float]:
    """Sample autocorrelations at lags ``0..nlags`` (lag 0 is 1.0).

    Uses the usual biased estimator (denominator ``sum((x - mean)**2)`` for every lag), which
    keeps the autocorrelation sequence positive semi-definite.
    """
    int_at_least(nlags, "nlags", 0)
    values = finite_series(x, "x", minimum=2)
    n = len(values)
    if nlags >= n:
        raise ValueError(f"nlags must be < len(x) = {n}, got {nlags}")
    mean = sum(values) / n
    d = [v - mean for v in values]
    c0 = sum(v * v for v in d)
    if c0 <= 0.0 or is_flat(values):
        raise ValueError("x is constant; autocorrelation is undefined")
    return [1.0] + [sum(d[t] * d[t - k] for t in range(k, n)) / c0 for k in range(1, nlags + 1)]


def pacf(x: Sequence[float], nlags: int) -> list[float]:
    """Partial autocorrelations at lags ``0..nlags`` via Durbin-Levinson (lag 0 is 1.0)."""
    r = acf(x, nlags)
    out = [1.0]
    phi: list[float] = []
    var = 1.0
    for k in range(1, nlags + 1):
        num = r[k] - sum(phi[j] * r[k - 1 - j] for j in range(k - 1))
        a = num / var
        phi = [phi[j] - a * phi[k - 2 - j] for j in range(k - 1)] + [a]
        var *= 1.0 - a * a
        out.append(a)
        if var <= 0.0:
            var = 1e-300
    return out


def ljung_box(x: Sequence[float], lags: int | Sequence[int], *, model_df: int = 0) -> Table:
    """Ljung-Box portmanteau test as ``Table(lag, q_stat, p_value)``.

    ``lags`` is either an int ``h`` (tests ``h = 1..h`` cumulatively) or a sequence of lags.
    ``Q(h) = n (n + 2) sum_{k<=h} r_k^2 / (n - k)`` is chi-square with ``h - model_df``
    degrees of freedom under the null of no autocorrelation up to lag ``h``.  With an int
    ``lags`` and ``model_df > 0`` the lags ``h <= model_df`` have no test (``p_value`` is
    ``nan``, as in statsmodels); an explicit sequence must only hold lags above ``model_df``.
    Apply it to raw returns (little autocorrelation) and to ``|returns|`` (strong: volatility
    clustering).
    """
    int_at_least(model_df, "model_df", 0)
    from_int = isinstance(lags, int)
    if from_int:
        int_at_least(lags, "lags")  # also rejects a bool
        if lags <= model_df:
            raise ValueError("lags must exceed model_df")
        wanted = list(range(1, lags + 1))
    else:
        wanted = [int_at_least(h, "lag") for h in lags]
        if not wanted:
            raise ValueError("lags must not be empty")
    r = acf(x, max(wanted))
    n = len(x)
    cumulative: list[float] = [0.0]
    for k in range(1, max(wanted) + 1):
        cumulative.append(cumulative[-1] + r[k] * r[k] / (n - k))
    rows = []
    for h in wanted:
        q = n * (n + 2.0) * cumulative[h]
        if h <= model_df:
            if not from_int:
                raise ValueError("every lag must exceed model_df")
            rows.append((h, q, math.nan))
            continue
        rows.append((h, q, chi2_sf(q, h - model_df)))
    return table_from_tuples(rows, ("lag", "q_stat", "p_value"), "ljung_box")


def acf_table(x: Sequence[float], nlags: int, *, alpha: float = 0.05) -> Table:
    """``Table(lag, acf, lower, upper, q_stat, p_value)`` for lags ``1..nlags``.

    ``lower``/``upper`` are Bartlett bands around zero: ``±z * sqrt((1 + 2 sum_{j<k} r_j^2) / n)``;
    an ACF outside them is significantly non-zero.  ``q_stat``/``p_value`` are the cumulative
    Ljung-Box statistic up to each lag.
    """
    open_unit(alpha, "alpha")
    int_at_least(nlags, "nlags")
    r = acf(x, nlags)
    n = len(x)
    z = normal_ppf(1.0 - alpha / 2.0)
    lb = ljung_box(x, nlags)
    rows = []
    running = 0.0
    for k in range(1, nlags + 1):
        se = math.sqrt((1.0 + 2.0 * running) / n)
        rows.append((k, r[k], -z * se, z * se, lb["q_stat"][k - 1], lb["p_value"][k - 1]))
        running += r[k] * r[k]
    return table_from_tuples(rows, ("lag", "acf", "lower", "upper", "q_stat", "p_value"), "acf")
