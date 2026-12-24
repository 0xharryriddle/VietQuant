"""Weight post-processing for rebalancing: caps, delta limits, vol targeting, glide paths, drift.

The transforms of bt's algo stack and vectorbt PRO's portfolio optimiser as small pure functions
on weights (``dict`` by symbol or a plain sequence): :func:`limit_weights`, :func:`limit_deltas`,
:func:`scale_to_vol`, :func:`rebalance_over` / :class:`RebalanceOver` and the drift triggers
:func:`drift`, :func:`drifted_weights`, :class:`DriftTrigger`, :func:`drift_rebalance_bars`.
Calendar rules live in :mod:`vietquant.core.schedule`; the strategy that chains them is
:class:`vietquant.backtest.pipeline.PipelineStrategy`.

Not modelled: settlement.  :func:`rebalance_over` does not know which shares are still unsettled
(T+2 on HOSE), so a glide path may ask for sales of shares that cannot be sold yet; the engine
then reports the rejection.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TypeVar

from vietquant.portfolio.risk import portfolio_returns

W = TypeVar("W", dict[str, float], list[float])

__all__ = [
    "DriftTrigger",
    "RebalanceOver",
    "drift",
    "drift_rebalance_bars",
    "drifted_weights",
    "limit_deltas",
    "limit_weights",
    "rebalance_over",
    "scale_to_vol",
]

_METRICS = ("max_abs", "l1")


def _finite(value: float, name: str, *, positive: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    return float(value)


def _cap_leg(values: list[float], cap: float) -> list[float]:
    """Cap nonnegative ``values`` at ``cap``, redistributing the excess proportionally."""
    total = math.fsum(values)
    if total > cap * len(values) * (1 + 1e-12):
        raise ValueError(
            f"cannot cap {len(values)} weights summing to {total:.6g} at {cap}: "
            "the cap times the number of weights is below the total"
        )
    out = list(values)
    capped: set[int] = set()
    for _ in range(len(values) + 1):
        over = [i for i in range(len(values)) if i not in capped and out[i] > cap]
        if not over:
            break
        capped.update(over)
        free = [i for i in range(len(values)) if i not in capped]
        remaining = total - cap * len(capped)
        base = math.fsum(values[i] for i in free)
        for i in over:
            out[i] = cap
        if not free:
            break
        for i in free:
            out[i] = remaining * values[i] / base if base > 0 else remaining / len(free)
    return out


def limit_weights(weights: W, cap: float) -> W:
    """Cap every ``|w_i|`` at ``cap`` and give the excess to the uncapped weights in proportion.

    Long and short legs are capped separately, so ``Σ w`` and the gross exposure are preserved,
    no ``|w_i|`` exceeds ``cap`` and the order of the weights is kept (a larger weight never ends
    below a smaller one).  Raises ``ValueError`` when a leg cannot fit under the cap
    (``cap × count < leg total``).
    """
    cap = _finite(cap, "cap")
    if isinstance(weights, Mapping):
        names: list[str] | None = list(weights)
        values = [float(weights[k]) for k in weights]
    else:
        names = None
        values = [float(v) for v in weights]
    if not all(math.isfinite(v) for v in values):
        raise ValueError("weights must be finite")
    longs = [i for i, v in enumerate(values) if v > 0]
    shorts = [i for i, v in enumerate(values) if v < 0]
    out = list(values)
    for idx, sign in ((longs, 1.0), (shorts, -1.0)):
        if idx:
            capped = _cap_leg([sign * values[i] for i in idx], cap)
            for i, v in zip(idx, capped, strict=True):
                out[i] = sign * v
    if names is not None:
        return dict(zip(names, out, strict=True))  # type: ignore[return-value]
    return out  # type: ignore[return-value]


def limit_deltas(
    target: Mapping[str, float],
    current: Mapping[str, float],
    max_change: float | None = None,
    *,
    max_turnover: float | None = None,
) -> dict[str, float]:
    """Move from ``current`` towards ``target`` by at most ``max_change`` per asset (bt's
    ``LimitDeltas``) and at most ``max_turnover`` of total ``Σ|Δ|`` (all deltas are scaled by the
    same factor).  Missing symbols count as 0.  The union of symbols is returned."""
    if max_change is None and max_turnover is None:
        raise ValueError("give max_change and/or max_turnover")
    names = sorted({*target, *current})
    delta = {s: float(target.get(s, 0.0)) - float(current.get(s, 0.0)) for s in names}
    if max_change is not None:
        limit = _finite(max_change, "max_change")
        delta = {s: max(-limit, min(limit, d)) for s, d in delta.items()}
    if max_turnover is not None:
        budget = _finite(max_turnover, "max_turnover")
        moved = math.fsum(abs(d) for d in delta.values())
        if moved > budget:
            delta = {s: d * budget / moved for s, d in delta.items()}
    return {s: float(current.get(s, 0.0)) + delta[s] for s in names}


def scale_to_vol(
    weights: W,
    returns: Sequence[Sequence[float]],
    target: float,
    *,
    names: Sequence[str] | None = None,
    periods_per_year: int = 252,
    max_leverage: float | None = None,
) -> tuple[W, float]:
    """Scale ``weights`` so that the annualised volatility of the portfolio over ``returns``
    (``T x N`` period returns) equals ``target``: returns ``(scaled, factor)``.  The columns of
    ``returns`` follow ``names`` when given (weights missing from a mapping count as 0), else the
    order of the weights as given (a mapping's own order, never a sorted one); a mapping whose
    length differs from the number of columns needs ``names``.  Volatility is the sample
    standard deviation (``T - 1``) times ``√periods_per_year`` of the constant-weight portfolio
    return series, so the in-sample volatility of the scaled series is exactly ``target``.

    ``max_leverage`` caps the factor so that ``Σ|w|`` stays at or below it (the volatility is then
    below the target).  Raises ``ValueError`` for a zero-volatility portfolio."""
    target = _finite(target, "target")
    if isinstance(periods_per_year, bool) or periods_per_year < 1:
        raise ValueError("periods_per_year must be a positive integer")
    if isinstance(weights, Mapping):
        if names is None and returns and len(weights) != len(returns[0]):
            raise ValueError(
                f"returns have {len(returns[0])} columns but the weights name {len(weights)} "
                "symbols: pass names= in the column order"
            )
        order = list(names) if names is not None else list(weights)
        vec = [float(weights.get(s, 0.0)) for s in order]
    else:
        vec = [float(v) for v in weights]
    series = portfolio_returns(vec, returns)
    if len(series) < 2:
        raise ValueError("need at least two return rows")
    mean = math.fsum(series) / len(series)
    var = math.fsum((v - mean) ** 2 for v in series) / (len(series) - 1)
    vol = math.sqrt(var * periods_per_year)
    if vol <= 0:
        raise ValueError("the portfolio has zero volatility over the window")
    factor = target / vol
    if max_leverage is not None:
        gross = math.fsum(abs(v) for v in vec)
        if gross > 0:
            factor = min(factor, _finite(max_leverage, "max_leverage") / gross)
    if isinstance(weights, Mapping):
        return {s: float(w) * factor for s, w in weights.items()}, factor  # type: ignore[return-value]
    return [v * factor for v in vec], factor  # type: ignore[return-value]


def rebalance_over(
    current: Mapping[str, float], target: Mapping[str, float], n_bars: int
) -> list[dict[str, float]]:
    """Glide path: ``n_bars`` weight vectors ``current + (k/n)(target - current)``, ``k = 1..n``;
    the last is exactly ``target`` (bt's ``RebalanceOverTime`` trades equal slices of the total
    change).  Symbols absent on one side count as 0."""
    if isinstance(n_bars, bool) or not isinstance(n_bars, int) or n_bars < 1:
        raise ValueError("n_bars must be a positive integer")
    names = sorted({*current, *target})
    out = []
    for k in range(1, n_bars + 1):
        if k == n_bars:
            out.append({s: float(target.get(s, 0.0)) for s in names})
        else:
            out.append(
                {
                    s: float(current.get(s, 0.0))
                    + k / n_bars * (float(target.get(s, 0.0)) - float(current.get(s, 0.0)))
                    for s in names
                }
            )
    return out


class RebalanceOver:
    """Stateful glide: :meth:`start` with the weights held and the target, then :meth:`next` once
    per bar returns the next intermediate target until the last (the target) and then ``None``."""

    def __init__(self, n_bars: int) -> None:
        if isinstance(n_bars, bool) or not isinstance(n_bars, int) or n_bars < 1:
            raise ValueError("n_bars must be a positive integer")
        self.n_bars = n_bars
        self._path: list[dict[str, float]] = []

    @property
    def active(self) -> bool:
        return bool(self._path)

    def start(self, current: Mapping[str, float], target: Mapping[str, float]) -> None:
        self._path = rebalance_over(current, target, self.n_bars)[::-1]

    def next(self) -> dict[str, float] | None:
        return self._path.pop() if self._path else None

    def cancel(self) -> None:
        self._path = []


def drift(
    current: Mapping[str, float], target: Mapping[str, float], metric: str = "max_abs"
) -> float:
    """Weight-set distance: ``max_abs`` = ``max_i |w_i - t_i|``, ``l1`` = ``Σ|w_i - t_i|``."""
    if metric not in _METRICS:
        raise ValueError(f"metric must be one of {_METRICS}")
    names = {*current, *target}
    gaps = [abs(float(current.get(s, 0.0)) - float(target.get(s, 0.0))) for s in names]
    return max(gaps, default=0.0) if metric == "max_abs" else math.fsum(gaps)


def drifted_weights(weights: Mapping[str, float], returns: Mapping[str, float]) -> dict[str, float]:
    """Weights after one period without trading: ``w_i (1 + r_i) / (cash + Σ w_j (1 + r_j))`` with
    ``cash = 1 - Σ w`` earning nothing (a missing return counts as 0)."""
    grown = {s: float(w) * (1.0 + float(returns.get(s, 0.0))) for s, w in weights.items()}
    cash = 1.0 - math.fsum(float(w) for w in weights.values())
    total = cash + math.fsum(grown.values())
    if total <= 0:
        raise ValueError("portfolio value is not positive after the period")
    return {s: v / total for s, v in grown.items()}


@dataclass(frozen=True, slots=True)
class DriftTrigger:
    """Rebalance when :func:`drift` strictly exceeds ``threshold`` (``max_abs`` or ``l1``)."""

    threshold: float
    metric: str = "max_abs"

    def __post_init__(self) -> None:
        _finite(self.threshold, "threshold", positive=False)
        if self.threshold < 0:
            raise ValueError("threshold must be nonnegative")
        if self.metric not in _METRICS:
            raise ValueError(f"metric must be one of {_METRICS}")

    def __call__(self, current: Mapping[str, float], target: Mapping[str, float]) -> bool:
        return drift(current, target, self.metric) > self.threshold


def drift_rebalance_bars(
    target: Mapping[str, float],
    returns: Sequence[Mapping[str, float]],
    trigger: DriftTrigger,
) -> list[int]:
    """Bars (indices into ``returns``) after which a drift-triggered rebalance to ``target``
    happens, holding from ``target`` at the start and resetting to it at each trigger (no costs)."""
    held = dict(target)
    out = []
    for i, step in enumerate(returns):
        held = drifted_weights(held, step)
        if trigger(held, target):
            out.append(i)
            held = dict(target)
    return out
