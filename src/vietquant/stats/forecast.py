"""Out-of-sample forecast evaluation: ``R²_oos`` and the Diebold–Mariano test.

``oos_r2`` follows Gu, Kelly and Xiu, "Empirical Asset Pricing via Machine Learning", *Review
of Financial Studies* 33(5), 2020: by default the benchmark forecast is **zero**, not the
historical mean.  For individual-stock returns the historical mean is so noisy that beating
it is easy, which inflates ``R²``; against zero a positive value means the model predicts
better than "no change".

``diebold_mariano`` tests equal expected loss of two forecasts (Diebold and Mariano 1995) with
the Harvey, Leybourne and Newbold (1997) small-sample correction and Student-t reference.
The long-run variance of the loss differential uses autocovariances up to lag ``h − 1``
(rectangular kernel, the ``h``-step forecast's MA(h − 1) structure); if that estimate is not
positive, Bartlett (Newey–West) weights are used instead and ``kernel`` says so.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from vietquant.stats._validate import finite_series, int_at_least, same_length
from vietquant.stats.distributions import t_sf

_LOSSES = ("squared", "absolute")


def oos_r2(
    actuals: Sequence[float],
    predictions: Sequence[float],
    benchmark: Sequence[float] | None = None,
) -> float:
    """``1 − Σ(y − ŷ)² / Σ(y − b)²`` with ``b = 0`` unless a ``benchmark`` forecast is given."""
    y = finite_series(actuals, "actuals", minimum=1)
    p = finite_series(predictions, "predictions")
    same_length(actuals=y, predictions=p)
    b = [0.0] * len(y) if benchmark is None else finite_series(benchmark, "benchmark")
    same_length(actuals=y, benchmark=b)
    denom = math.fsum((v - w) ** 2 for v, w in zip(y, b, strict=True))
    if denom <= 0.0:
        raise ValueError("the benchmark forecast is exact; R² is undefined")
    return 1.0 - math.fsum((v - w) ** 2 for v, w in zip(y, p, strict=True)) / denom


@dataclass(frozen=True, slots=True)
class DieboldMariano:
    """``mean_diff`` = mean of ``loss(a) − loss(b)``: negative means forecast ``a`` is better.

    ``statistic`` is the HLN-corrected DM statistic and ``pvalue`` its two-sided Student-t
    p-value with ``n − 1`` degrees of freedom.
    """

    statistic: float
    pvalue: float
    mean_diff: float
    n: int
    horizon: int
    loss: str
    kernel: str


def loss_differential(
    actuals: Sequence[float],
    forecast_a: Sequence[float],
    forecast_b: Sequence[float],
    loss: str = "squared",
) -> list[float]:
    """``L(y − a) − L(y − b)`` per period for ``loss`` in ``("squared", "absolute")``."""
    if loss not in _LOSSES:
        raise ValueError(f"loss must be one of {_LOSSES}")
    y = finite_series(actuals, "actuals")
    a = finite_series(forecast_a, "forecast_a")
    b = finite_series(forecast_b, "forecast_b")
    same_length(actuals=y, forecast_a=a, forecast_b=b)
    if loss == "squared":
        return [(v - p) ** 2 - (v - q) ** 2 for v, p, q in zip(y, a, b, strict=True)]
    return [abs(v - p) - abs(v - q) for v, p, q in zip(y, a, b, strict=True)]


def dm_test(
    differential: Sequence[float], horizon: int = 1, loss: str = "squared"
) -> DieboldMariano:
    """Diebold–Mariano test on a precomputed loss-differential series (``a − b``)."""
    d = finite_series(differential, "differential", minimum=3)
    h = int_at_least(horizon, "horizon", 1)
    n = len(d)
    if h >= n:
        raise ValueError("horizon must be smaller than the number of periods")
    mean = math.fsum(d) / n
    centred = [v - mean for v in d]

    def autocov(k: int) -> float:
        return math.fsum(centred[t] * centred[t - k] for t in range(k, n)) / n

    gammas = [autocov(k) for k in range(h)]
    kernel = "rectangular"
    var = gammas[0] + 2.0 * math.fsum(gammas[1:])
    if var <= 0.0:
        kernel = "bartlett"
        var = gammas[0] + 2.0 * math.fsum((1.0 - k / h) * gammas[k] for k in range(1, h))
    if var <= 0.0:
        raise ValueError("the loss differential has zero variance; the forecasts are identical")
    dm = mean / math.sqrt(var / n)
    correction = math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = dm * correction
    return DieboldMariano(stat, min(1.0, 2.0 * t_sf(abs(stat), n - 1)), mean, n, h, loss, kernel)


def diebold_mariano(
    actuals: Sequence[float],
    forecast_a: Sequence[float],
    forecast_b: Sequence[float],
    *,
    horizon: int = 1,
    loss: str = "squared",
) -> DieboldMariano:
    """Test ``E[L(y − a)] = E[L(y − b)]`` for two forecasts of the same series."""
    return dm_test(loss_differential(actuals, forecast_a, forecast_b, loss), horizon, loss)


__all__ = ["DieboldMariano", "diebold_mariano", "dm_test", "loss_differential", "oos_r2"]
