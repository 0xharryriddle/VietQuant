"""Scoring rules for value-at-risk and expected-shortfall forecasts (standard library only).

Sign convention (the one of :mod:`vietquant.risk.backtest`): ``returns`` are profit-and-loss
numbers or returns with losses negative; ``var`` and ``es`` are positive loss forecasts at
coverage level ``level``; a violation is ``-return > var``.  ``None`` entries of any series are
skipped.  With ``alpha = 1 - level``, the forecast quantile ``v = -var`` and the forecast tail
mean ``e = -es`` of the return ``y``:

* Quantile (pinball, tick) loss: ``L = (1{y < v} - alpha) (v - y)``.  It is non-negative and
  its expectation is smallest when ``v`` is the true ``alpha``-quantile.
* Fissler-Ziegel loss ``FZ0`` of Patton, Ziegel and Chen (2019):
  ``L = -1{y <= v} (v - y) / (alpha e) + v / e + ln(-e) - 1``, defined for ``e <= v < 0``, that
  is ``es >= var > 0``.  Its expectation is smallest at the true quantile and tail mean
  together.  It can be negative; only differences between forecasts matter.  ``FZ0`` is the
  member of the Fissler-Ziegel class whose loss differences are homogeneous of degree zero.

A lower average score is better.  Scores rank forecasts; they do not say whether a forecast is
acceptable (use the tests of :mod:`vietquant.risk.backtest` for that).

Public functions:

* :func:`pinball_loss` -- the per-period quantile loss of VaR forecasts.
* :func:`fz0_loss` -- the per-period joint loss of (VaR, ES) forecasts.
* :func:`mean_pinball_loss`, :func:`mean_fz0_loss` -- the average scores.
* :func:`compare_forecasts` -- average scores of two forecast series and the Diebold-Mariano
  test of equal expected loss (:func:`vietquant.stats.forecast.dm_test`).

References:
    Koenker, R. and Bassett, G. (1978), "Regression quantiles", Econometrica 46(1), 33,
    doi:10.2307/1913643.
    Gneiting, T. (2011), "Making and evaluating point forecasts", Journal of the American
    Statistical Association 106(494), 746-762, doi:10.1198/jasa.2011.r10138.
    Fissler, T. and Ziegel, J. (2016), "Higher order elicitability and Osband's principle",
    Annals of Statistics 44(4), 1680-1707, doi:10.1214/16-AOS1439.
    Patton, A., Ziegel, J. and Chen, R. (2019), "Dynamic semiparametric models for expected
    shortfall (and value-at-risk)", Journal of Econometrics 211(2), 388-413,
    doi:10.1016/j.jeconom.2018.10.008.
    Diebold, F. and Mariano, R. (1995), "Comparing predictive accuracy", Journal of Business
    and Economic Statistics 13(3), 253-263, doi:10.1080/07350015.1995.10524599.

What this module does not do: no model-confidence set, no Murphy diagrams, no other member of
the Fissler-Ziegel class, and no multi-step forecasts beyond the ``horizon`` argument of the
Diebold-Mariano test.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from vietquant.risk.backtest import _aligned, _check_level
from vietquant.stats._validate import int_at_least
from vietquant.stats.forecast import DieboldMariano, dm_test

__all__ = [
    "ScoreComparison",
    "compare_forecasts",
    "fz0_loss",
    "mean_fz0_loss",
    "mean_pinball_loss",
    "pinball_loss",
]


def _pinball(rets: Sequence[float], var: Sequence[float], alpha: float) -> list[float]:
    return [((1.0 if r < -v else 0.0) - alpha) * (-v - r) for r, v in zip(rets, var, strict=True)]


def _fz0(
    rets: Sequence[float], var: Sequence[float], es: Sequence[float], alpha: float, name: str
) -> list[float]:
    out: list[float] = []
    for r, v, e in zip(rets, var, es, strict=True):
        if e < v:
            raise ValueError(f"{name} must be at least as large as the var forecast (es >= var)")
        shortfall = (-v - r) if r <= -v else 0.0
        out.append(shortfall / (alpha * e) + v / e + math.log(e) - 1.0)
    return out


def pinball_loss(
    returns: Sequence[float | None], var: Sequence[float | None], level: float
) -> list[float]:
    """Quantile loss of each scored period, in the units of ``returns``.

    ``(1 - alpha) (-return - var)`` on a violation and ``alpha (return + var)`` otherwise, with
    ``alpha = 1 - level``.  Always non-negative.
    """
    alpha = 1.0 - _check_level(level)
    rets, f = _aligned(returns, var=var)
    return _pinball(rets, f["var"], alpha)


def fz0_loss(
    returns: Sequence[float | None],
    var: Sequence[float | None],
    es: Sequence[float | None],
    level: float,
) -> list[float]:
    """``FZ0`` loss of each scored period for joint (VaR, ES) forecasts.

    Requires ``es >= var > 0`` in every scored period.  The value depends on the unit of the
    returns through ``ln(es)``; differences between two forecasts of the same series do not.
    """
    alpha = 1.0 - _check_level(level)
    rets, f = _aligned(returns, var=var, es=es)
    return _fz0(rets, f["var"], f["es"], alpha, "es")


def mean_pinball_loss(
    returns: Sequence[float | None], var: Sequence[float | None], level: float
) -> float:
    """Average of :func:`pinball_loss` over the scored periods."""
    losses = pinball_loss(returns, var, level)
    return math.fsum(losses) / len(losses)


def mean_fz0_loss(
    returns: Sequence[float | None],
    var: Sequence[float | None],
    es: Sequence[float | None],
    level: float,
) -> float:
    """Average of :func:`fz0_loss` over the scored periods."""
    losses = fz0_loss(returns, var, es, level)
    return math.fsum(losses) / len(losses)


@dataclass(frozen=True, slots=True)
class ScoreComparison:
    """Two forecast series scored on the same periods.

    ``loss`` is ``"pinball"`` or ``"fz0"``; ``mean_a`` and ``mean_b`` are the average scores
    over ``n`` periods.  ``dm`` is the Diebold-Mariano result on the differential ``a - b``:
    a negative ``dm.mean_diff`` (and ``dm.statistic``) means forecast ``a`` scored better.
    """

    loss: str
    mean_a: float
    mean_b: float
    n: int
    dm: DieboldMariano


def compare_forecasts(
    returns: Sequence[float | None],
    var_a: Sequence[float | None],
    var_b: Sequence[float | None],
    level: float,
    *,
    es_a: Sequence[float | None] | None = None,
    es_b: Sequence[float | None] | None = None,
    horizon: int = 1,
) -> ScoreComparison:
    """Compare two VaR (or VaR and ES) forecast series by their average score.

    Without ES forecasts the score is the pinball loss; with both ``es_a`` and ``es_b`` it is
    ``FZ0``.  Only periods where the return and all forecasts are present are scored, so both
    series are judged on the same periods.  The Diebold-Mariano test is
    :func:`vietquant.stats.forecast.dm_test` (Harvey-Leybourne-Newbold correction, Student-t
    reference) on the loss differential; it raises ``ValueError`` when the two loss series are
    identical.  The test compares forecasts, not models: it does not correct for parameter
    estimation.
    """
    alpha = 1.0 - _check_level(level)
    int_at_least(horizon, "horizon", 1)
    if (es_a is None) != (es_b is None):
        raise ValueError("give both es_a and es_b, or neither")
    rets, f = _aligned(returns, 3, var_a=var_a, var_b=var_b, es_a=es_a, es_b=es_b)
    if es_a is None:
        loss = "pinball"
        la = _pinball(rets, f["var_a"], alpha)
        lb = _pinball(rets, f["var_b"], alpha)
    else:
        loss = "fz0"
        la = _fz0(rets, f["var_a"], f["es_a"], alpha, "es_a")
        lb = _fz0(rets, f["var_b"], f["es_b"], alpha, "es_b")
    n = len(rets)
    dm = dm_test([a - b for a, b in zip(la, lb, strict=True)], horizon, loss)
    return ScoreComparison(loss, math.fsum(la) / n, math.fsum(lb) / n, n, dm)
