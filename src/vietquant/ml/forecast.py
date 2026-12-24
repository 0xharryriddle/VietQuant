"""Panel forecast comparison and conformal prediction intervals for walk-forward predictions.

:func:`compare_predictions` applies the evaluation protocol of Gu, Kelly and Xiu (*RFS* 2020)
to two prediction tables from :func:`~vietquant.ml.fit_predict_walk_forward`: ``R²_oos``
against a zero forecast for each model, and a Diebold–Mariano test on the per-timestamp
*cross-sectional mean* loss differential (so cross-sectional correlation of errors does not
overstate the evidence).  :func:`conformal_prediction_intervals` wraps each prediction in an
adaptive conformal interval (Gibbs and Candès, NeurIPS 2021) whose calibration only uses
labels already realised at the prediction time: each label is released at its own end (a
halted symbol's label later than ``h`` timestamps), and a table whose reveal times it cannot
tell is refused.  Stdlib only.
"""

from __future__ import annotations

import math
from collections.abc import Hashable
from dataclasses import dataclass
from typing import Any

from vietquant.ml.cv import _end_column, _horizon_windows
from vietquant.ml.models import _finite, label_horizon
from vietquant.stats._validate import int_at_least, open_unit
from vietquant.stats.conformal import ConformalResult, _check_gamma, aci_run
from vietquant.stats.forecast import DieboldMariano, dm_test, oos_r2
from vietquant.tables import Table

_LOSSES = ("squared", "absolute")


def _rows(predictions: Table, label: str) -> dict[tuple[Hashable, Hashable], tuple[float, float]]:
    missing = [c for c in ("symbol", "ts", "prediction", label) if c not in predictions]
    if missing:
        raise ValueError(f"predictions are missing column(s): {', '.join(missing)}")
    out: dict[tuple[Hashable, Hashable], tuple[float, float]] = {}
    for s, t, p, y in zip(
        predictions["symbol"], predictions["ts"], predictions["prediction"], predictions[label],
        strict=True,
    ):  # fmt: skip
        if _finite(p) and _finite(y):
            key = (s, t)
            if key in out:
                raise ValueError(f"duplicate prediction for symbol {s!r} at {t!r}")
            out[key] = (float(p), float(y))
    return out


@dataclass(frozen=True, slots=True)
class ForecastComparison:
    """Two prediction sets scored on the rows both cover (realised labels only).

    ``r2_oos_a`` / ``r2_oos_b``: pooled ``R²`` against a zero forecast.  ``dm``: the test on the
    per-timestamp mean of ``loss(a) − loss(b)``; a negative ``dm.mean_diff`` favours ``a``.
    ``per_period``: ``ts, n, loss_a, loss_b, diff``.
    """

    n_rows: int
    n_periods: int
    r2_oos_a: float
    r2_oos_b: float
    dm: DieboldMariano
    per_period: Table

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_rows": self.n_rows,
            "n_periods": self.n_periods,
            "r2_oos_a": self.r2_oos_a,
            "r2_oos_b": self.r2_oos_b,
            "dm_statistic": self.dm.statistic,
            "dm_pvalue": self.dm.pvalue,
            "dm_mean_diff": self.dm.mean_diff,
            "loss": self.dm.loss,
        }


def compare_predictions(
    predictions_a: Table,
    predictions_b: Table,
    label: str,
    *,
    horizon: int | None = None,
    loss: str = "squared",
) -> ForecastComparison:
    """Compare two walk-forward prediction tables on their common ``(symbol, ts)`` rows.

    ``horizon`` (bars; default parsed from a ``fwd_ret_<h>`` label, else 1) sets the lag
    structure of the Diebold–Mariano variance: overlapping ``h``-bar labels make the
    differential an MA(``h − 1``) process.
    """
    if loss not in _LOSSES:
        raise ValueError(f"loss must be one of {_LOSSES}")
    h = horizon if horizon is not None else (label_horizon(label) or 1)
    h = int_at_least(h, "horizon", 1)
    a, b = _rows(predictions_a, label), _rows(predictions_b, label)
    keys = sorted(a.keys() & b.keys(), key=lambda k: (k[1], str(k[0])))  # type: ignore[arg-type]
    if not keys:
        raise ValueError("the two prediction tables share no row with a realised label")
    for key in keys:
        if a[key][1] != b[key][1]:
            raise ValueError(f"the two tables disagree on the label of {key!r}")

    def lossf(err: float) -> float:
        return err * err if loss == "squared" else abs(err)

    periods: dict[Hashable, list[float]] = {}
    for key in keys:
        (pa, y), (pb, _) = a[key], b[key]
        bucket = periods.setdefault(key[1], [0.0, 0.0, 0.0])
        bucket[0] += 1.0
        bucket[1] += lossf(y - pa)
        bucket[2] += lossf(y - pb)
    stamps = list(periods)
    la = [periods[t][1] / periods[t][0] for t in stamps]
    lb = [periods[t][2] / periods[t][0] for t in stamps]
    diff = [x - z for x, z in zip(la, lb, strict=True)]
    if len(diff) < 3:
        raise ValueError("need at least 3 common timestamps for the Diebold-Mariano test")
    ys = [a[k][1] for k in keys]
    return ForecastComparison(
        n_rows=len(keys),
        n_periods=len(stamps),
        r2_oos_a=oos_r2(ys, [a[k][0] for k in keys]),
        r2_oos_b=oos_r2(ys, [b[k][0] for k in keys]),
        dm=dm_test(diff, h, loss),
        per_period=Table(
            {
                "ts": stamps,
                "n": [int(periods[t][0]) for t in stamps],
                "loss_a": la,
                "loss_b": lb,
                "diff": diff,
            },
            name="forecast_comparison",
        ),
    )


def conformal_prediction_intervals(
    predictions: Table,
    label: str,
    *,
    alpha: float = 0.1,
    gamma: float = 0.005,
    horizon: int | None = None,
    window: int | None = None,
    warmup: int = 100,
    label_end: str | None = None,
) -> ConformalResult:
    """Adaptive conformal intervals around every walk-forward prediction.

    Rows are processed by timestamp.  The prediction at timestamp index ``i`` is calibrated on
    absolute residuals of rows whose label is realised by then, and ``α`` takes one ACI step
    per released timestamp with that timestamp's mean miss rate.  A row's ``h``-bar label
    (``horizon``, default parsed from a ``fwd_ret_<h>`` label, else 1) is released at the first
    timestamp at or after its end, and never before ``h`` timestamps after the row.  The end
    comes from the column ``label_end`` names, else from the table's ``label_end_<h>`` (of the
    ``fwd_ret_<h>`` label, else of ``horizon``).  Without one, ``h`` timestamps of the table
    are counted, which is exact only when every symbol has a row at each timestamp between its
    first and last rows.  When one does not (a halted symbol, or a skipped prediction), a
    generic ``label_end`` column is read instead, and without it the call raises
    ``ValueError``, as it does for a realised label without an end on such a table (see
    :func:`vietquant.ml.cv.sample_windows`).  ``window`` keeps the latest residuals (``None``:
    all); ``warmup`` residuals are needed before the first interval.  The result's ``table``
    adds ``symbol`` and ``ts`` to the usual conformal columns; ``covered`` is ``None`` where the
    label is not realised.
    """
    for column in ("symbol", "ts", "prediction", label):
        if column not in predictions:
            raise ValueError(f"predictions are missing column {column!r}")
    alpha = open_unit(alpha, "alpha")
    gamma = _check_gamma(gamma)
    h = horizon if horizon is not None else (label_horizon(label) or 1)
    h = int_at_least(h, "horizon", 1)
    warmup = int_at_least(warmup, "warmup", 1)
    if window is not None:
        window = int_at_least(window, "window", warmup)
    windows = _horizon_windows(
        predictions,
        h,
        column=label_end or _end_column(predictions, label_horizon(label)),
        labels=predictions[label],
        label=label,
    )
    order = sorted(range(len(predictions)), key=lambda i: windows.start[i])
    pred: list[float] = []
    act: list[float | None] = []
    for i in order:
        p = predictions["prediction"][i]
        if not _finite(p):
            raise ValueError("every prediction must be a finite number")
        pred.append(float(p))
        y = predictions[label][i]
        act.append(float(y) if _finite(y) else None)
    lower, upper, alphas, covered = aci_run(
        pred,
        act,
        [windows.start[i] for i in order],
        alpha=alpha,
        gamma=gamma,
        delay=h,
        window=window,
        warmup=warmup,
        one_sided=False,
        release=[windows.end[i] for i in order],
    )
    scored = [c for c in covered if c is not None]
    widths = [
        u - lo
        for lo, u in zip(lower, upper, strict=True)
        if lo is not None and u is not None and math.isfinite(u - lo)
    ]
    table = Table(
        {
            "symbol": [predictions["symbol"][i] for i in order],
            "ts": [predictions["ts"][i] for i in order],
            "prediction": pred,
            "actual": act,
            "lower": lower,
            "upper": upper,
            "alpha_t": alphas,
            "covered": covered,
        },
        name="conformal_predictions",
    )
    return ConformalResult(
        table,
        1.0 - alpha,
        sum(scored) / len(scored) if scored else None,
        len(scored),
        gamma,
        math.fsum(widths) / len(widths) if widths else None,
    )


__all__ = ["ForecastComparison", "compare_predictions", "conformal_prediction_intervals"]
