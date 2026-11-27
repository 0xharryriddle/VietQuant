"""Fit impact-model coefficients from a run's own fills and the bars they traded in.

For every fill the realised signed slippage is ``y = side * (price / reference - 1)`` where the
reference is the fill bar's open (what a market order slips from) or the previous bar's close
(the decision-time price).  The regressors come from the bar: ``sigma`` (the Parkinson range
volatility of the fill bar) and the participation ``q = min(1, quantity / volume)``.

* :func:`fit_sqrt_impact` fits ``y = c * sigma * sqrt(q)`` (the ``sqrt_impact`` slippage model's
  ``coefficient``) by least squares through the origin.
* :func:`fit_almgren_chriss` fits ``y = eta * sigma * q**beta + gamma / 2 * sigma * q**alpha *
  (shares_out / volume)**delta`` (the ``almgren_chriss`` model with its default 1/2 permanent
  fraction): linear least squares for ``eta`` and ``gamma`` at each ``beta`` of a grid, keeping
  the best ``beta``.

Both are consistent when the fills follow the model plus zero-mean noise.  Real fills also carry
tick rounding, price-band clamps and the spread, so treat a fit as an estimate with the reported
standard error, not a measurement.  Stdlib only (float arithmetic; this is analytics, not
accounting).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from vietquant.core.domain import Bar, to_ns

_PARKINSON = 2.0 * math.sqrt(math.log(2.0))
REFERENCES = ("open", "prev_close")


@dataclass(frozen=True, slots=True)
class ImpactObservation:
    symbol: str
    ts_ns: int
    side: int
    quantity: float
    price: float
    reference: float
    volume: float
    sigma: float

    @property
    def slippage(self) -> float:
        """Signed adverse slippage as a fraction of the reference price."""
        return self.side * (self.price / self.reference - 1.0)

    @property
    def participation(self) -> float:
        return min(1.0, self.quantity / self.volume) if self.volume > 0 else 1.0


@dataclass(frozen=True, slots=True)
class Calibration:
    """A fit: ``params`` are the model's own parameter names (usable as the ``slippage`` object
    of a lab config); ``r2`` is uncentred (the models have no intercept)."""

    model: str
    params: dict[str, float]
    n: int
    r2: float
    rmse: float
    stderr: dict[str, float]
    skipped: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "params": self.params,
            "n": self.n,
            "r2": self.r2,
            "rmse": self.rmse,
            "stderr": self.stderr,
            "skipped": self.skipped,
        }

    def slippage_config(self) -> dict[str, Any]:
        """``{"model": ..., **params}`` ready for ``BacktestConfig`` JSON."""
        return {"model": self.model, **{k: str(v) for k, v in self.params.items()}}


def _timestamp(row: Mapping[str, Any]) -> int:
    if row.get("ts_ns") is not None:
        return int(row["ts_ns"])
    value = row.get("ts", row.get("timestamp"))
    if isinstance(value, datetime):
        return to_ns(value)
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        text = value.strip()
        if text.lstrip("-").isdigit():
            return int(text)
        return to_ns(datetime.fromisoformat(text.replace("Z", "+00:00")))
    raise ValueError("a fill needs ts (ISO-8601 with offset) or ts_ns")


def _side(value: Any) -> int:
    text = str(getattr(value, "value", value)).strip().lower()
    if text in ("buy", "b", "1", "+1"):
        return 1
    if text in ("sell", "s", "-1"):
        return -1
    raise ValueError(f"unknown side {value!r}")


def build_observations(
    fills: Iterable[Mapping[str, Any]],
    bars: Iterable[Bar],
    *,
    reference: str = "open",
    taker_only: bool = True,
) -> tuple[list[ImpactObservation], int]:
    """Join fills (mappings with ``symbol``, ``ts``/``ts_ns``, ``side``, ``quantity``, ``price``
    and optionally ``liquidity``) to the bars they traded in.  Returns the observations and the
    number of fills skipped (no bar at the fill time, no volume or no previous bar for
    ``prev_close``, maker fills when ``taker_only``).  Fills must carry the bar's close time, as
    the engine's fills do."""
    if reference not in REFERENCES:
        raise ValueError(f"reference must be one of {list(REFERENCES)}")
    series: dict[str, dict[int, tuple[int, Bar]]] = {}
    ordered: dict[str, list[Bar]] = {}
    for bar in bars:
        ordered.setdefault(bar.symbol, []).append(bar)
    for symbol, rows in ordered.items():
        rows.sort(key=lambda b: b.ts_ns)
        series[symbol] = {b.ts_ns: (i, b) for i, b in enumerate(rows)}
    out: list[ImpactObservation] = []
    skipped = 0
    for row in fills:
        if (
            taker_only
            and str(getattr(row.get("liquidity"), "value", row.get("liquidity"))).lower() == "maker"
        ):
            skipped += 1
            continue
        found = series.get(str(row["symbol"]), {}).get(_timestamp(row))
        if found is None:
            skipped += 1
            continue
        index, bar = found
        if reference == "open":
            ref = float(bar.open)
        elif index == 0:
            skipped += 1
            continue
        else:
            ref = float(ordered[bar.symbol][index - 1].close)
        volume = float(bar.volume)
        quantity = float(row["quantity"])
        if volume <= 0 or not quantity > 0:
            skipped += 1
            continue
        sigma = math.log(float(bar.high) / float(bar.low)) / _PARKINSON
        out.append(
            ImpactObservation(
                bar.symbol,
                bar.ts_ns,
                _side(row["side"]),
                quantity,
                float(row["price"]),
                ref,
                volume,
                sigma,
            )
        )
    return out, skipped


def _solve(columns: list[list[float]], y: list[float]) -> list[float]:
    """Least squares through the origin for 1 or 2 regressors (normal equations)."""
    k = len(columns)
    gram = [
        [sum(a * b for a, b in zip(columns[i], columns[j], strict=True)) for j in range(k)]
        for i in range(k)
    ]
    rhs = [sum(a * b for a, b in zip(columns[i], y, strict=True)) for i in range(k)]
    if k == 1:
        if gram[0][0] <= 0:
            raise ValueError("no variation in the regressor: cannot fit")
        return [rhs[0] / gram[0][0]]
    det = gram[0][0] * gram[1][1] - gram[0][1] * gram[1][0]
    if abs(det) <= 1e-12 * gram[0][0] * gram[1][1]:
        raise ValueError("the regressors are collinear: cannot fit both coefficients")
    return [
        (rhs[0] * gram[1][1] - rhs[1] * gram[0][1]) / det,
        (gram[0][0] * rhs[1] - gram[1][0] * rhs[0]) / det,
    ]


def _stats(
    columns: list[list[float]], y: list[float], beta: list[float]
) -> tuple[float, float, list[float]]:
    n, k = len(y), len(columns)
    resid = [
        yi - sum(b * c[i] for b, c in zip(beta, columns, strict=True)) for i, yi in enumerate(y)
    ]
    sse = sum(r * r for r in resid)
    syy = sum(v * v for v in y)
    r2 = 1.0 - sse / syy if syy > 0 else 0.0
    dof = max(n - k, 1)
    s2 = sse / dof
    if k == 1:
        errs = [math.sqrt(s2 / sum(v * v for v in columns[0]))]
    else:
        g = [
            [sum(a * b for a, b in zip(columns[i], columns[j], strict=True)) for j in range(2)]
            for i in range(2)
        ]
        det = g[0][0] * g[1][1] - g[0][1] * g[1][0]
        errs = [math.sqrt(s2 * g[1][1] / det), math.sqrt(s2 * g[0][0] / det)]
    return r2, math.sqrt(sse / n), errs


def fit_sqrt_impact(observations: list[ImpactObservation], *, skipped: int = 0) -> Calibration:
    """Least-squares ``coefficient`` of ``sigma * sqrt(participation)`` (``sqrt_impact``)."""
    if len(observations) < 2:
        raise ValueError("need at least 2 observations to calibrate")
    x = [o.sigma * math.sqrt(o.participation) for o in observations]
    y = [o.slippage for o in observations]
    (c,) = _solve([x], y)
    r2, rmse, errs = _stats([x], y, [c])
    return Calibration(
        "sqrt_impact", {"coefficient": c}, len(y), r2, rmse, {"coefficient": errs[0]}, skipped
    )


def fit_almgren_chriss(
    observations: list[ImpactObservation],
    *,
    shares_out: float | None = None,
    alpha: float = 1.0,
    delta: float = 0.25,
    betas: Iterable[float] | None = None,
    skipped: int = 0,
) -> Calibration:
    """Fit ``eta``, ``gamma`` and ``beta`` of the ``almgren_chriss`` model (``alpha`` and
    ``delta`` fixed; ``shares_out=None`` drops the turnover factor).  ``betas`` is the grid for
    the temporary exponent (default 0.3 to 1.0 step 0.05); the permanent and temporary terms must
    be distinguishable, so data with a single participation level cannot identify both."""
    if len(observations) < 3:
        raise ValueError("need at least 3 observations to calibrate")
    grid = list(betas) if betas is not None else [0.3 + 0.05 * i for i in range(15)]
    if not grid or any(not 0.0 < b <= 2.0 for b in grid):
        raise ValueError("betas must lie in (0, 2]")
    y = [o.slippage for o in observations]
    perm = [
        o.sigma
        * o.participation**alpha
        * ((shares_out / o.volume) ** delta if shares_out is not None else 1.0)
        for o in observations
    ]
    best: tuple[float, float, list[list[float]], list[float]] | None = None
    for beta in grid:
        temp = [o.sigma * o.participation**beta for o in observations]
        columns = [temp, [0.5 * p for p in perm]]
        try:
            coef = _solve(columns, y)
        except ValueError:
            continue
        sse = sum(
            (yi - coef[0] * a - coef[1] * b) ** 2
            for yi, a, b in zip(y, columns[0], columns[1], strict=True)
        )
        if best is None or sse < best[0]:
            best = (sse, beta, columns, coef)
    if best is None:
        raise ValueError("the temporary and permanent regressors are collinear: cannot fit")
    _, beta, columns, coef = best
    r2, rmse, errs = _stats(columns, y, coef)
    params = {"eta": coef[0], "gamma": coef[1], "beta": beta, "alpha": alpha, "delta": delta}
    if shares_out is not None:
        params["shares_out"] = shares_out
    return Calibration(
        "almgren_chriss", params, len(y), r2, rmse, {"eta": errs[0], "gamma": errs[1]}, skipped
    )


def calibrate_impact(
    fills: Iterable[Mapping[str, Any]],
    bars: Iterable[Bar],
    *,
    model: str = "sqrt_impact",
    reference: str = "open",
    taker_only: bool = True,
    shares_out: float | None = None,
) -> Calibration:
    """Join ``fills`` to ``bars`` and fit ``model`` (``sqrt_impact`` or ``almgren_chriss``)."""
    observations, skipped = build_observations(
        fills, bars, reference=reference, taker_only=taker_only
    )
    if model == "sqrt_impact":
        return fit_sqrt_impact(observations, skipped=skipped)
    if model == "almgren_chriss":
        return fit_almgren_chriss(observations, shares_out=shares_out, skipped=skipped)
    raise ValueError("model must be 'sqrt_impact' or 'almgren_chriss'")


__all__ = [
    "Calibration",
    "ImpactObservation",
    "build_observations",
    "calibrate_impact",
    "fit_almgren_chriss",
    "fit_sqrt_impact",
]
