"""Fractional differentiation (López de Prado, *Advances in Financial Machine Learning*, ch. 5).

Integer differencing makes a price series stationary but erases its memory.  The fractional
difference ``(1 - B)^d x_t = sum_k w_k x_{t-k}`` with ``w_0 = 1`` and
``w_k = -w_{k-1} (d - k + 1) / k`` keeps memory for ``0 < d < 1``; ``d = 1`` is the ordinary
first difference (``w = (1, -1, 0, ...)``) and ``d = 0`` the identity.

* :func:`frac_diff_ffd` - fixed-width window: weights are cut once ``|w_k| < thres``, so every
  output uses the same window and the series is stationary-friendly (AFML 5.4).
* :func:`frac_diff` - expanding window with the AFML 5.2 weight-loss cut-off ``thres``.
* :func:`min_ffd` - smallest ``d`` on a grid whose FFD series passes an ADF test
  (:func:`vietquant.stats.adf.adf_test`), with the correlation to the original series.

Every output at ``t`` uses ``x[<= t]`` only (causal); entries without a full window are ``nan``.
Pure Python, float arithmetic.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from vietquant.stats._validate import finite_series
from vietquant.stats.adf import ADFResult, adf_test
from vietquant.tables import Table

_NAN = float("nan")


def _check_d(d: float) -> float:
    if isinstance(d, bool) or not isinstance(d, int | float) or not math.isfinite(d) or d < 0:
        raise ValueError(f"d must be a finite number >= 0, got {d!r}")
    return float(d)


def frac_diff_weights(d: float, size: int) -> list[float]:
    """The first ``size`` weights ``w_0..w_{size-1}`` of ``(1 - B)^d`` (``w_0 = 1``)."""
    _check_d(d)
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise ValueError("size must be a positive integer")
    w = [1.0]
    for k in range(1, size):
        w.append(-w[-1] * (d - k + 1) / k)
    return w


def ffd_weights(d: float, thres: float = 1e-5, *, max_width: int = 100_000) -> list[float]:
    """Weights ``w_0, w_1, ...`` up to (excluding) the first with ``|w_k| < thres``.

    For ``d`` an integer the weights reach exactly 0 and stop there (``d = 1`` gives
    ``[1, -1]``).  ``max_width`` guards against ``d`` so small that the window explodes.
    """
    _check_d(d)
    if not thres > 0:
        raise ValueError("thres must be positive")
    w = [1.0]
    k = 1
    while k < max_width:
        nxt = -w[-1] * (d - k + 1) / k
        if abs(nxt) < thres:
            break
        w.append(nxt)
        k += 1
    else:
        raise ValueError(f"window exceeds max_width={max_width}; raise thres or d")
    return w


def frac_diff_ffd(x: Sequence[float], d: float, thres: float = 1e-5) -> list[float]:
    """Fixed-width-window fractional difference; the first ``width - 1`` entries are ``nan``.

    ``out[t] = sum_{k < width} w_k x[t-k]`` with ``width = len(ffd_weights(d, thres))``.
    """
    values = finite_series(x, "x")
    w = ffd_weights(d, thres)
    width = len(w)
    out = [_NAN] * len(values)
    for t in range(width - 1, len(values)):
        out[t] = math.fsum(w[k] * values[t - k] for k in range(width))
    return out


def frac_diff(x: Sequence[float], d: float, thres: float = 0.01) -> list[float]:
    """Expanding-window fractional difference with AFML snippet 5.2's weight-loss cut-off.

    ``out[t] = sum_{k <= t} w_k x[t-k]`` for ``t`` from ``skip`` on, where ``skip`` is the number
    of normalised cumulative absolute weights above ``thres`` (``thres = 1`` keeps everything);
    earlier entries are ``nan``.  Unlike :func:`frac_diff_ffd` the window grows, so the output is
    not stationary-friendly at the start; AFML prefers the fixed window.
    """
    values = finite_series(x, "x")
    _check_d(d)
    if not 0 < thres <= 1:
        raise ValueError("thres must be in (0, 1]")
    n = len(values)
    w = frac_diff_weights(d, n)
    # AFML getWeights returns the weights oldest-first, so the cumulative weight is taken over
    # the reversed list (the largest |w_k|, k small, sit at the end).
    reverse = list(reversed(w))
    cum = []
    acc = 0.0
    for v in reverse:
        acc += abs(v)
        cum.append(acc)
    total = cum[-1]
    skip = sum(1 for c in cum if c / total > thres)
    out = [_NAN] * n
    for t in range(skip, n):
        out[t] = math.fsum(w[k] * values[t - k] for k in range(t + 1))
    return out


@dataclass(frozen=True, slots=True)
class MinFFD:
    """Result of :func:`min_ffd`: ``d`` is the smallest passing grid value (``None`` if none).

    ``table`` has one row per grid value: ``d, width, adf_stat, pvalue, critical_5pct, corr,
    stationary``.  ``corr`` is the Pearson correlation of the FFD series with the input over
    their common support.
    """

    d: float | None
    table: Table
    result: ADFResult | None


def _pearson(a: list[float], b: list[float]) -> float:
    n = len(a)
    ma, mb = math.fsum(a) / n, math.fsum(b) / n
    sa = math.fsum((v - ma) ** 2 for v in a)
    sb = math.fsum((v - mb) ** 2 for v in b)
    if sa == 0 or sb == 0:
        return _NAN
    return math.fsum((u - ma) * (v - mb) for u, v in zip(a, b, strict=True)) / math.sqrt(sa * sb)


def min_ffd(
    x: Sequence[float],
    d_grid: Sequence[float] | None = None,
    *,
    adf_alpha: float = 0.05,
    thres: float = 1e-5,
    regression: str = "c",
    maxlag: int | None = 1,
) -> MinFFD:
    """Smallest ``d`` in ``d_grid`` for which the FFD series rejects a unit root (AFML 5.5).

    Pass prices or log-prices (AFML uses log-prices).  The grid defaults to
    ``0.0, 0.1, ..., 1.0``; it is scanned in ascending order and all rows are reported.  A ``d``
    whose window leaves too few observations for the ADF test is reported with ``nan`` and
    treated as failing.  ``maxlag`` is the ADF lag order (AFML uses 1; ``None`` lets AIC pick).
    """
    values = finite_series(x, "x", minimum=20)
    grid = sorted(set(d_grid)) if d_grid is not None else [i / 10 for i in range(11)]
    if not grid:
        raise ValueError("d_grid must not be empty")
    rows: list[dict[str, object]] = []
    best: float | None = None
    best_result: ADFResult | None = None
    for d in grid:
        series = frac_diff_ffd(values, d, thres)
        width = len(ffd_weights(d, thres))
        kept = series[width - 1 :]
        row: dict[str, object] = {"d": float(d), "width": width}
        try:
            res = adf_test(
                kept,
                regression=regression,  # type: ignore[arg-type]
                lags=maxlag,
                autolag=None if maxlag is not None else "aic",
                alpha=adf_alpha,
            )
        except ValueError:
            row.update(adf_stat=_NAN, pvalue=_NAN, critical_5pct=_NAN, corr=_NAN, stationary=False)
            rows.append(row)
            continue
        row.update(
            adf_stat=res.statistic,
            pvalue=res.pvalue,
            critical_5pct=res.critical_values["5%"],
            corr=_pearson(values[width - 1 :], kept),
            stationary=res.reject_unit_root,
        )
        rows.append(row)
        if best is None and res.reject_unit_root:
            best, best_result = float(d), res
    cols = ("d", "width", "adf_stat", "pvalue", "critical_5pct", "corr", "stationary")
    return MinFFD(best, Table.from_rows(rows, cols, name="min_ffd"), best_result)
