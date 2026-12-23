"""Per-regime performance and returns-level regime filtering / sizing."""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence

from vietquant import analytics
from vietquant.tables import Table

_COLUMNS = (
    "regime",
    "bars",
    "share",
    "ann_return",
    "ann_vol",
    "sharpe",
    "hit_rate",
    "max_drawdown",
)
_CANONICAL = ("trend_quiet", "trend_volatile", "range_quiet", "range_volatile")


def _check_returns(returns: Sequence[float | None]) -> None:
    for r in returns:
        if r is not None and (isinstance(r, bool) or not math.isfinite(r)):
            raise ValueError("returns must be finite numbers or None")


def regime_performance(
    returns: Sequence[float | None],
    labels: Sequence[str | None],
    *,
    periods_per_year: int = 252,
    risk_free: float | Sequence[float] = 0.0,
) -> Table:
    """Performance of ``returns`` split by the regime label on the *same* bar.

    Pass labels already lagged to the decision time (e.g. ``RegimeResult.mask`` style shift,
    or the label known at the previous close) when ``returns`` are strategy returns.  Bars
    where the return or label is ``None`` are skipped.  ``ann_return`` is the arithmetic mean
    times ``periods_per_year``; ``ann_vol`` and ``sharpe`` use the sample standard deviation;
    ``max_drawdown`` (<= 0) is taken on the compounded returns of that regime's bars only.
    Statistics that need two bars (or non-zero variance) are ``None``.
    """
    if len(returns) != len(labels):
        raise ValueError("returns and labels must have equal length")
    if isinstance(periods_per_year, bool) or not isinstance(periods_per_year, int):
        raise ValueError("periods_per_year must be a positive integer")
    if periods_per_year < 1:
        raise ValueError("periods_per_year must be a positive integer")
    _check_returns(returns)
    groups: dict[str, list[float]] = {}
    excess: dict[str, list[float]] = {}
    adjusted = analytics._excess_over(
        [0.0 if r is None else r for r in returns], risk_free, periods_per_year
    )
    for r, label, e in zip(returns, labels, adjusted, strict=True):
        if r is not None and label is not None:
            groups.setdefault(label, []).append(float(r))
            excess.setdefault(label, []).append(e)
    total = sum(len(v) for v in groups.values())
    order = [x for x in _CANONICAL if x in groups] + sorted(set(groups) - set(_CANONICAL))
    rows = []
    for regime in order:
        values = groups[regime]
        mean = statistics.fmean(values)
        sd = statistics.stdev(values) if len(values) > 1 else None
        equity = peak = 1.0
        worst = 0.0
        for r in values:
            equity *= 1.0 + r
            peak = max(peak, equity)
            worst = min(worst, equity / peak - 1.0)
        rows.append(
            {
                "regime": regime,
                "bars": len(values),
                "share": len(values) / total,
                "ann_return": mean * periods_per_year,
                "ann_vol": None if sd is None else sd * math.sqrt(periods_per_year),
                "sharpe": analytics.sharpe_ratio(excess[regime], periods_per_year),
                "hit_rate": sum(1 for r in values if r > 0) / len(values),
                "max_drawdown": worst,
            }
        )
    return Table.from_rows(rows, _COLUMNS, name="regime_performance")


def apply_regime(
    returns: Sequence[float | None],
    allowed_or_weights: Sequence[bool | float | None],
    *,
    shift: int = 1,
) -> list[float]:
    """Filter (booleans) or size (floats) a return series by a regime series, without look-ahead.

    ``out[t] = returns[t] * w[t - shift]`` where ``w`` is the allow mask (``True`` = 1.0,
    ``False`` = 0.0) or the weight; a ``None`` weight (regime unknown) counts as 0, as do the
    first ``shift`` bars and ``None`` returns.  With the default ``shift=1`` the regime known
    at the close of ``t - 1`` decides the exposure to bar ``t``.  ``shift=0`` uses the
    same-bar regime, which is look-ahead; it exists only to demonstrate the bias.
    """
    if len(returns) != len(allowed_or_weights):
        raise ValueError("returns and allowed_or_weights must have equal length")
    if isinstance(shift, bool) or not isinstance(shift, int) or shift < 0:
        raise ValueError("shift must be an integer >= 0")
    _check_returns(returns)
    weights: list[float] = []
    for w in allowed_or_weights:
        if w is None:
            weights.append(0.0)
        elif isinstance(w, bool):
            weights.append(1.0 if w else 0.0)
        elif isinstance(w, int | float) and math.isfinite(w):
            weights.append(float(w))
        else:
            raise ValueError("allowed_or_weights must be booleans, finite numbers or None")
    return [
        0.0 if r is None or t < shift else float(r) * weights[t - shift]
        for t, r in enumerate(returns)
    ]
