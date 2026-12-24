"""Pure-float performance, risk and factor analytics for the VietQuant lab.

Conventions shared by every function:

* Returns are simple period returns; annualization multiplies by ``periods_per_year``.  A
  function that receives only returns cannot see the bar spacing, so its ``periods_per_year``
  defaults to 252 (daily bars of a 5-day market): pass 52 for weekly bars, 12 for monthly, or
  :func:`resolve_periods_per_year` of the bar timestamps.  :func:`performance_summary`, which
  receives the timestamps, infers it from them.
* Dispersion uses the sample standard deviation (``n - 1``).
* Undefined statistics (too few points, zero variance) are ``None``, never NaN/inf.  This holds
  for a flat series in :func:`sharpe_ratio` and :func:`sortino_ratio` as well, and for the Sharpe
  ratio of a practically constant series (standard deviation at most 1/1000 of the mean, such as
  cash accruing interest with rounding noise); code that must rank or average such values maps
  ``None`` to a number explicitly where it compares them.
* VaR/CVaR are positive loss numbers, one definition everywhere (see :func:`value_at_risk`);
  drawdowns are non-positive fractions of the compounded wealth path (:func:`max_drawdown_amount`
  is the same measure in the currency units of the input).
* Sharpe and Sortino here are the single implementations: ``ask``, ``research``, ``hft.stats``,
  ``rl.tune`` and ``portfolio.riskmeasures`` call them.  The compounded drawdown here is the
  reporting definition; ``portfolio.riskmeasures`` measures drawdown on the additive
  cumulative-return path by default (linear in the weights, for its optimisers) and uses this one
  only with ``compounded=True``.

This module imports nothing from the engine or order book: it consumes plain
floats, sequences and dicts.
"""

from __future__ import annotations

import itertools
import math
import random
import warnings
from bisect import bisect_left
from collections import Counter, deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from statistics import NormalDist
from typing import Any

from vietquant.core.domain import NS_PER_DAY, NS_PER_SECOND, from_ns

_NORMAL = NormalDist()
_EULER_GAMMA = 0.5772156649015329
_FLAT = 1e-12
#: A series whose standard deviation is at most this fraction of its absolute mean is practically
#: constant: its per-period Sharpe ratio would be 1000 or more, an artefact of rounding, not risk.
NEAR_CONSTANT = 1e-3
_BUY = "buy"


# --------------------------------------------------------------------------- basics


def _finite(values: Sequence[float], name: str = "values") -> Sequence[float]:
    """Reject NaN/inf: sorting, ``max`` and comparisons would otherwise turn them into a wrong
    but plausible number instead of an error."""
    if not all(map(math.isfinite, values)):
        raise ValueError(f"{name} must be finite (no NaN or inf)")
    return values


def _mean(values: Sequence[float]) -> float:
    return math.fsum(values) / len(values)


def _std(values: Sequence[float]) -> float | None:
    """Sample standard deviation; ``None`` when undefined or numerically flat."""
    n = len(values)
    if n < 2:
        return None
    _finite(values)
    mean = _mean(values)
    std = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (n - 1))
    return None if std <= _FLAT * max(abs(mean), _FLAT) else std


def _central_moment(values: Sequence[float], order: int, mean: float) -> float:
    return math.fsum((v - mean) ** order for v in values) / len(values)


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) != len(ys):
        raise ValueError("series must have equal length")
    if len(xs) < 2:
        return None
    mx, my = _mean(xs), _mean(ys)
    sxx = math.fsum((x - mx) ** 2 for x in xs)
    syy = math.fsum((y - my) ** 2 for y in ys)
    if sxx <= _FLAT * max(mx * mx, _FLAT) or syy <= _FLAT * max(my * my, _FLAT):
        return None
    sxy = math.fsum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    return max(-1.0, min(1.0, sxy / math.sqrt(sxx * syy)))


def _quantile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolated quantile of an ascending sequence."""
    position = q * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def simple_returns(values: Sequence[float]) -> list[float]:
    """Simple period returns ``v[i]/v[i-1] - 1``; previous values must be positive."""
    _finite(values)
    out: list[float] = []
    for previous, current in zip(values, values[1:], strict=False):
        if previous <= 0.0:
            raise ValueError("values must be positive")
        out.append(current / previous - 1.0)
    return out


def log_returns(values: Sequence[float]) -> list[float]:
    """Log returns ``ln(v[i]/v[i-1])``; all values must be positive."""
    _finite(values)
    if any(v <= 0.0 for v in values):
        raise ValueError("values must be positive")
    return [math.log(b / a) for a, b in zip(values, values[1:], strict=False)]


# --------------------------------------------------------------------------- drawdown


def drawdown_series(values: Sequence[float]) -> list[float]:
    """Fractional distance below the running peak (``<= 0``).

    Only the first value must be positive; a ruined account (value ``<= 0``) shows a
    drawdown of ``-100%`` or worse rather than being rejected.
    """
    _finite(values)
    if values and values[0] <= 0.0:
        raise ValueError("first value must be positive")
    out: list[float] = []
    peak = 0.0
    for value in values:
        peak = max(peak, value)
        out.append(value / peak - 1.0)
    return out


def max_drawdown(values: Sequence[float]) -> tuple[float, int, int, int | None]:
    """Return ``(depth, peak_idx, trough_idx, recovery_idx)`` of the deepest drawdown.

    ``depth`` is a non-positive fraction; ``recovery_idx`` is the first index at or
    above the prior peak, or ``None`` if never recovered.
    """
    if not values:
        raise ValueError("values must not be empty")
    drawdowns = drawdown_series(values)
    trough = min(range(len(values)), key=drawdowns.__getitem__)
    peak = max(range(trough + 1), key=lambda i: (values[i], -i))
    recovery = next((i for i in range(trough + 1, len(values)) if values[i] >= values[peak]), None)
    return drawdowns[trough], peak, trough, recovery


def max_drawdown_amount(values: Sequence[float]) -> float:
    """Largest peak-to-trough fall of ``values`` in the units of ``values`` (``>= 0``).

    This is the currency-unit twin of :func:`max_drawdown`, which gives the same event as a
    fraction of the peak.  Use it for equity curves that start at zero or go negative (P&L
    paths), where a fraction is undefined.  Empty input gives ``0.0``.
    """
    _finite(values)
    peak = -math.inf
    worst = 0.0
    for value in values:
        peak = max(peak, value)
        worst = max(worst, peak - value)
    return worst


def _max_drawdown_duration(values: Sequence[float]) -> int:
    """Longest peak-to-recovery span in periods (unrecovered runs end at the last index)."""
    longest = 0
    peak_value = values[0]
    peak_idx = 0
    underwater = False
    for i, value in enumerate(values):
        if value >= peak_value:
            if underwater:
                longest = max(longest, i - peak_idx)
            peak_value, peak_idx, underwater = value, i, False
        else:
            underwater = True
    return max(longest, len(values) - 1 - peak_idx) if underwater else longest


# --------------------------------------------------------------------------- ratios


def annualized_return(returns: Sequence[float], periods_per_year: int = 252) -> float | None:
    """Geometric annualized return; ``None`` if empty or wealth reaches zero."""
    if not returns:
        return None
    _finite(returns, "returns")
    growth = math.prod(1.0 + r for r in returns)
    if growth <= 0.0:
        return None
    return growth ** (periods_per_year / len(returns)) - 1.0


def annualized_volatility(returns: Sequence[float], periods_per_year: int = 252) -> float | None:
    std = _std(returns)
    return None if std is None else std * math.sqrt(periods_per_year)


def _sharpe_of(excess: Sequence[float], periods_per_year: int) -> float | None:
    std = _std(excess)
    if std is None:
        return None
    mean = _mean(excess)
    if std <= NEAR_CONSTANT * abs(mean):
        return None
    return mean / std * math.sqrt(periods_per_year)


def _sortino_of(excess: Sequence[float], periods_per_year: int) -> float | None:
    if len(excess) < 2:
        return None
    _finite(excess, "returns")
    downside = math.sqrt(math.fsum(min(e, 0.0) ** 2 for e in excess) / len(excess))
    if downside <= _FLAT * _FLAT:
        return None
    return _mean(excess) / downside * math.sqrt(periods_per_year)


def _sharpe_basis(rate: float | Sequence[float]) -> str:
    if not isinstance(rate, int | float):
        return "excess_series"
    return "raw" if rate == 0 else "excess_annual"


def _excess_over(
    returns: Sequence[float], risk_free: float | Sequence[float], periods_per_year: int = 1
) -> Sequence[float]:
    """Simple returns less an annual scalar/ppy or an aligned strip of period returns."""
    if isinstance(risk_free, int | float):
        if isinstance(risk_free, bool) or not math.isfinite(risk_free):
            raise ValueError("risk_free must be a finite annual rate")
        if risk_free == 0:
            return returns
        rate = risk_free / periods_per_year
        return [r - rate for r in returns]
    if len(risk_free) != len(returns):
        raise ValueError("risk_free must have one rate per return period")
    _finite(risk_free, "risk_free")
    return [r - f for r, f in zip(returns, risk_free, strict=True)]


def sharpe_ratio(
    returns: Sequence[float], periods_per_year: int = 252, risk_free: float = 0.0
) -> float | None:
    """Annualized ``mean/std`` of excess returns; ``risk_free`` is an annual rate.

    ``None`` for fewer than two returns, a flat series, or a practically constant one (standard
    deviation at most :data:`NEAR_CONSTANT` times the absolute mean)."""
    return _sharpe_of(_excess_over(returns, risk_free, periods_per_year), periods_per_year)


def sortino_ratio(
    returns: Sequence[float], periods_per_year: int = 252, risk_free: float = 0.0
) -> float | None:
    """Annualized mean excess return over downside deviation versus 0 across all periods."""
    return _sortino_of(_excess_over(returns, risk_free, periods_per_year), periods_per_year)


def sharpe_ratio_series(
    returns: Sequence[float], risk_free: Sequence[float], periods_per_year: int = 252
) -> float | None:
    """:func:`sharpe_ratio` with a time-varying risk-free rate: ``risk_free[k]`` is the simple
    risk-free return of period ``k`` (same length as ``returns``).  A constant sequence of
    ``rate / periods_per_year`` gives exactly ``sharpe_ratio(..., risk_free=rate)``."""
    return _sharpe_of(_excess_over(returns, risk_free), periods_per_year)


def sortino_ratio_series(
    returns: Sequence[float], risk_free: Sequence[float], periods_per_year: int = 252
) -> float | None:
    """:func:`sortino_ratio` with a per-period risk-free return sequence."""
    return _sortino_of(_excess_over(returns, risk_free), periods_per_year)


def calmar_ratio(returns: Sequence[float], periods_per_year: int = 252) -> float | None:
    """CAGR divided by the absolute maximum drawdown of the compounded path."""
    cagr = annualized_return(returns, periods_per_year)
    if cagr is None:
        return None
    equity = [1.0]
    for r in returns:
        equity.append(equity[-1] * (1.0 + r))
    depth = max_drawdown(equity)[0]
    return None if depth == 0.0 else cagr / abs(depth)


def _tail_losses(returns: Sequence[float], level: float) -> tuple[list[float], int]:
    """Ascending losses and the 1-based tail index ``k = ceil(level * T)`` (float-noise safe)."""
    _check_open_unit(level, "level")
    losses = sorted(-r for r in _finite(returns, "returns"))
    k = min(len(losses), max(1, math.ceil(level * len(losses) - 1e-12)))
    return losses, k


def value_at_risk(returns: Sequence[float], level: float = 0.95) -> float | None:
    """Historical VaR as a positive loss: the ``ceil(level * T)``-th smallest loss.

    This is the lower end of the level-``level`` quantile interval of the losses (a type-1,
    inverse-empirical-CDF quantile, no interpolation), the ``VaR`` of the Rockafellar-Uryasev
    formula used by :func:`conditional_value_at_risk`, so ``CVaR >= VaR`` always holds.  It is
    not the linearly interpolated (type-7) quantile that ``numpy.quantile`` returns by default:
    for losses ``1..50`` at 0.95 this gives 48 where type-7 gives 47.55.  ``None`` for an empty
    series.
    """
    _check_open_unit(level, "level")
    if not returns:
        return None
    losses, k = _tail_losses(returns, level)
    return losses[k - 1]


def conditional_value_at_risk(returns: Sequence[float], level: float = 0.95) -> float | None:
    """Historical expected shortfall, Rockafellar-Uryasev: ``VaR + E[(L - VaR)+] / (1 - level)``.

    The tail boundary is fractional, so the measure is coherent (sub-additive) for every sample
    size.  When ``level * T`` is an integer it is the mean of the worst ``(1 - level) * T``
    losses; for losses ``1..50`` at 0.95 it is 49.2 (the mean of the worst three would be 49.0,
    which ignores that the tail holds only 2.5 observations).  ``None`` for an empty series.
    """
    _check_open_unit(level, "level")
    if not returns:
        return None
    losses, k = _tail_losses(returns, level)
    var = losses[k - 1]
    tail = math.fsum(max(v - var, 0.0) for v in losses)
    return var + tail / ((1.0 - level) * len(losses))


def _check_open_unit(value: float, name: str) -> None:
    if not 0.0 < value < 1.0:
        raise ValueError(f"{name} must be in (0, 1)")


def skewness(returns: Sequence[float]) -> float | None:
    """Population skewness ``m3 / m2^1.5``."""
    if len(returns) < 3 or _std(returns) is None:
        return None
    mean = _mean(returns)
    return _central_moment(returns, 3, mean) / _central_moment(returns, 2, mean) ** 1.5


def excess_kurtosis(returns: Sequence[float]) -> float | None:
    """Population excess kurtosis ``m4 / m2^2 - 3``."""
    if len(returns) < 4 or _std(returns) is None:
        return None
    mean = _mean(returns)
    return _central_moment(returns, 4, mean) / _central_moment(returns, 2, mean) ** 2 - 3.0


def kurtosis(returns: Sequence[float]) -> float | None:
    """Population kurtosis ``m4 / m2^2`` (3 for a normal): ``excess_kurtosis + 3``.

    This is the convention :func:`probabilistic_sharpe_ratio` and
    :func:`deflated_sharpe_ratio` take.
    """
    excess = excess_kurtosis(returns)
    return None if excess is None else excess + 3.0


def _check_paired(returns: Sequence[float], benchmark: Sequence[float]) -> None:
    if len(returns) != len(benchmark):
        raise ValueError("returns and benchmark must have equal length")


def beta_alpha(
    returns: Sequence[float],
    benchmark_returns: Sequence[float],
    periods_per_year: int = 252,
    risk_free: float | Sequence[float] = 0.0,
) -> tuple[float, float] | None:
    """OLS ``(beta, annualized alpha)`` of returns on benchmark returns.

    ``risk_free`` (an annual rate, or one simple risk-free return per period) is subtracted from
    both series first, so alpha is Jensen's alpha ``(mean(r - rf) - beta * mean(b - rf)) * ppy``;
    with ``0`` it is the intercept of the regression on raw returns."""
    _check_paired(returns, benchmark_returns)
    returns = _excess_over(returns, risk_free, periods_per_year)
    benchmark_returns = _excess_over(benchmark_returns, risk_free, periods_per_year)
    if len(returns) < 2 or _std(benchmark_returns) is None:
        return None
    _finite(returns, "returns")
    mb, mr = _mean(benchmark_returns), _mean(returns)
    cov = math.fsum((b - mb) * (r - mr) for b, r in zip(benchmark_returns, returns, strict=True))
    var = math.fsum((b - mb) ** 2 for b in benchmark_returns)
    beta = cov / var
    return beta, (mr - beta * mb) * periods_per_year


def _active(returns: Sequence[float], benchmark: Sequence[float]) -> list[float]:
    _check_paired(returns, benchmark)
    return [r - b for r, b in zip(returns, benchmark, strict=True)]


def tracking_error(
    returns: Sequence[float], benchmark_returns: Sequence[float], periods_per_year: int = 252
) -> float | None:
    return annualized_volatility(_active(returns, benchmark_returns), periods_per_year)


def information_ratio(
    returns: Sequence[float], benchmark_returns: Sequence[float], periods_per_year: int = 252
) -> float | None:
    """Annualized mean active return over active-return standard deviation."""
    active = _active(returns, benchmark_returns)
    std = _std(active)
    return None if std is None else _mean(active) / std * math.sqrt(periods_per_year)


# --------------------------------------------------------------------------- rolling


def rolling(
    values: Sequence[float], window: int, fn: Callable[[Sequence[float]], float | None]
) -> list[float | None]:
    """Apply ``fn`` to each trailing window; the first ``window - 1`` entries are ``None``."""
    if window < 1:
        raise ValueError("window must be positive")
    return [
        fn(values[i - window + 1 : i + 1]) if i + 1 >= window else None for i in range(len(values))
    ]


def rolling_sharpe(
    returns: Sequence[float], window: int, periods_per_year: int = 252, risk_free: float = 0.0
) -> list[float | None]:
    return rolling(returns, window, lambda w: sharpe_ratio(w, periods_per_year, risk_free))


def rolling_volatility(
    returns: Sequence[float], window: int, periods_per_year: int = 252
) -> list[float | None]:
    return rolling(returns, window, lambda w: annualized_volatility(w, periods_per_year))


# --------------------------------------------------------------------------- distributions


def monthly_returns(ts_ns: Sequence[int], equity: Sequence[float]) -> list[dict[str, float]]:
    """Calendar-month (UTC) returns from month-end equity, first month based on ``equity[0]``."""
    _check_series(ts_ns, equity)
    out: list[dict[str, float]] = []
    base = equity[0] if equity else 0.0
    month_end: tuple[int, int] | None = None
    last = base
    for ts, value in zip(ts_ns, equity, strict=True):
        moment = from_ns(ts)
        key = (moment.year, moment.month)
        if month_end is not None and key != month_end:
            out.append(_month_row(month_end, base, last))
            base = last
        month_end, last = key, value
    if month_end is not None:
        out.append(_month_row(month_end, base, last))
    return out


def _month_row(key: tuple[int, int], base: float, last: float) -> dict[str, float]:
    if base <= 0.0:
        raise ValueError("equity must be positive")
    return {"year": key[0], "month": key[1], "value": last / base - 1.0}


def _check_series(ts_ns: Sequence[int], values: Sequence[float]) -> None:
    if len(ts_ns) != len(values):
        raise ValueError("timestamps and values must have equal length")
    if any(b <= a for a, b in zip(ts_ns, ts_ns[1:], strict=False)):
        raise ValueError("timestamps must be strictly increasing")


def histogram(values: Sequence[float], bins: int) -> tuple[list[float], list[int]]:
    """Equal-width histogram ``(edges, counts)``; the maximum falls in the last bin."""
    if bins < 1:
        raise ValueError("bins must be positive")
    if not values:
        raise ValueError("values must not be empty")
    _finite(values)
    low, high = min(values), max(values)
    if low == high:
        low, high = low - 0.5, high + 0.5
    width = (high - low) / bins
    edges = [low + width * i for i in range(bins)] + [high]
    counts = [0] * bins
    for value in values:
        counts[min(int((value - low) / width), bins - 1)] += 1
    return edges, counts


def correlation_matrix(
    series: Mapping[str, Sequence[float]],
) -> tuple[list[str], list[list[float | None]]]:
    """Pearson correlation matrix in mapping order; undefined entries are ``None``."""
    symbols = list(series)
    if len({len(series[s]) for s in symbols}) > 1:
        raise ValueError("series must have equal length")
    matrix: list[list[float | None]] = [[None] * len(symbols) for _ in symbols]
    for i, a in enumerate(symbols):
        for j in range(i, len(symbols)):
            value = _pearson(series[a], series[symbols[j]])
            matrix[i][j] = matrix[j][i] = value
    return symbols, matrix


# --------------------------------------------------------------------------- Sharpe inference


def _sr_variance(sr: float, skew: float, kurtosis: float, rho: float) -> float:
    """``n`` times the asymptotic variance of a per-period Sharpe estimate ``sr``.

    López de Prado, Lipton & Zoonekynd (2025, "How to use the Sharpe ratio") for AR(1) returns
    with first-order autocorrelation ``rho``, skewness and non-excess kurtosis::

        (1+ρ)/(1-ρ) - (1+ρ+ρ²)/(1-ρ²)·skew·sr + (1+ρ²)/(1-ρ²)·(kurtosis-1)/4·sr²

    ``rho = 0`` gives the i.i.d. term ``1 - skew·sr + (kurtosis-1)/4·sr²`` of Bailey & López de
    Prado exactly (every coefficient is 1.0).  A positive ``rho`` widens the variance, because a
    trending series has fewer independent observations than it has periods.
    """
    if not -1.0 < rho < 1.0:
        raise ValueError(f"rho must lie in (-1, 1), got {rho!r}")
    rho2 = rho * rho
    return (
        (1.0 + rho) / (1.0 - rho)
        - (1.0 + rho + rho2) / (1.0 - rho2) * skew * sr
        + (1.0 + rho2) / (1.0 - rho2) * (kurtosis - 1.0) / 4.0 * sr * sr
    )


def probabilistic_sharpe_ratio(
    sr: float, sr_benchmark: float, n_obs: int, skew: float, kurtosis: float, rho: float = 0.0
) -> float | None:
    """Bailey & López de Prado (2014) PSR with a non-annualized ``sr``.

    ``kurtosis`` is the non-excess kurtosis (3 for a normal).  ``rho`` is the first-order
    autocorrelation of the returns (``-1 < rho < 1``); the default ``0`` treats them as
    independent, and a positive value lowers the PSR (see :func:`_sr_variance`).
    """
    variance = _sr_variance(sr, skew, kurtosis, rho)
    if n_obs < 2 or variance <= 0.0:
        return None
    return _NORMAL.cdf((sr - sr_benchmark) * math.sqrt(n_obs - 1) / math.sqrt(variance))


def expected_max_sharpe(n_trials: int, sr_variance: float) -> float:
    """Expected maximum Sharpe of ``n_trials`` unskilled trials (non-annualized)."""
    if n_trials < 1:
        raise ValueError("n_trials must be positive")
    if sr_variance < 0.0:
        raise ValueError("sr_variance must be non-negative")
    if n_trials == 1:
        return 0.0
    return math.sqrt(sr_variance) * (
        (1.0 - _EULER_GAMMA) * _NORMAL.inv_cdf(1.0 - 1.0 / n_trials)
        + _EULER_GAMMA * _NORMAL.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
    )


def deflated_sharpe_ratio(
    sr: float,
    n_obs: int,
    skew: float,
    kurtosis: float,
    n_trials: int,
    sr_variance: float,
    rho: float = 0.0,
) -> float | None:
    """PSR against the expected maximum Sharpe of ``n_trials`` independent trials.

    ``sr`` and ``sr_variance`` are per period, like every input here: ``sr_variance`` is the
    variance across the trials of their non-annualized Sharpe ratios.  The variance of annualized
    ratios is ``periods_per_year`` times larger and silently gives a DSR near 0; it cannot be
    detected from the value.  ``rho`` is the first-order autocorrelation of the selected trial's
    returns (see :func:`probabilistic_sharpe_ratio`).
    """
    benchmark = expected_max_sharpe(n_trials, sr_variance)
    return probabilistic_sharpe_ratio(sr, benchmark, n_obs, skew, kurtosis, rho)


def _sharpe_moments(returns: Sequence[float]) -> tuple[float, int, float, float] | None:
    """``(per-period Sharpe, n, skewness, kurtosis)`` or ``None`` if any is undefined."""
    sr = sharpe_ratio(returns, 1)
    skew, kurt = skewness(returns), kurtosis(returns)
    if sr is None or skew is None or kurt is None:
        return None
    return sr, len(returns), skew, kurt


def psr(returns: Sequence[float], sr_benchmark: float = 0.0, rho: float = 0.0) -> float | None:
    """PSR of raw ``returns``: skewness, non-excess kurtosis and the per-period Sharpe are
    computed here, so no convention can be passed wrongly.

    ``sr_benchmark`` is a per-period (non-annualized) Sharpe; ``rho`` the first-order
    autocorrelation (see :func:`probabilistic_sharpe_ratio`).  ``None`` with fewer than four
    returns, a flat series or a practically constant one.
    """
    moments = _sharpe_moments(returns)
    if moments is None:
        return None
    sr, n, skew, kurt = moments
    return probabilistic_sharpe_ratio(sr, sr_benchmark, n, skew, kurt, rho)


def dsr(
    returns: Sequence[float], n_trials: int, sr_variance: float, rho: float = 0.0
) -> float | None:
    """DSR of raw ``returns`` (see :func:`psr`) against ``n_trials`` independent trials.

    ``sr_variance`` is the variance, across the trials, of their per-period Sharpe ratios.  It
    is a property of the search, not of this series: take it from the trials actually run.
    """
    moments = _sharpe_moments(returns)
    if moments is None:
        return None
    sr, n, skew, kurt = moments
    return deflated_sharpe_ratio(sr, n, skew, kurt, n_trials, sr_variance, rho)


def min_track_record_length(
    sr: float,
    sr_benchmark: float = 0.0,
    skew: float = 0.0,
    kurtosis: float = 3.0,
    confidence: float = 0.95,
    rho: float = 0.0,
) -> int | None:
    """Minimum track record length (Bailey & López de Prado 2012, eq. 13), in observations.

    ``1 + [1 - skew*sr + (kurtosis - 1)/4 * sr^2] * (z / (sr - sr_benchmark))^2`` with ``z`` the
    ``confidence`` quantile of the standard normal, rounded up: the number of return periods
    needed for the PSR of ``sr`` against ``sr_benchmark`` to reach ``confidence``.  ``sr`` and
    ``sr_benchmark`` are non-annualised (per observation); ``kurtosis`` is non-excess.  A nonzero
    ``rho`` (first-order autocorrelation) replaces the bracket with the AR(1) variance of
    :func:`probabilistic_sharpe_ratio`.  ``None`` when ``sr <= sr_benchmark`` (no length
    suffices) or the variance term is not positive.
    """
    _check_open_unit(confidence, "confidence")
    variance = _sr_variance(sr, skew, kurtosis, rho)
    if sr <= sr_benchmark or variance <= 0.0:
        return None
    z = _NORMAL.inv_cdf(confidence)
    return math.ceil(1.0 + variance * (z / (sr - sr_benchmark)) ** 2)


def min_backtest_length(n_trials: int, target_sharpe: float) -> float | None:
    """Minimum backtest length in years (Bailey, Borwein, López de Prado & Zhu 2014).

    ``n_trials`` unskilled strategies tested on ``Y`` years of data have annualised Sharpe
    estimates with standard deviation ``1 / sqrt(Y)``, so the best of them is expected to reach
    ``E[max_N] / sqrt(Y)`` (``E[max_N]`` = expected maximum of ``N`` standard normals, see
    :func:`expected_max_sharpe`).  The length is the smallest ``Y`` for which that expected
    maximum stays below ``target_sharpe`` (annualised): ``(E[max_N] / target_sharpe)^2``.  The
    paper's bound ``2 ln N / target_sharpe^2`` is slightly larger.  ``0.0`` for one trial;
    ``None`` when ``target_sharpe <= 0``.
    """
    if n_trials < 1:
        raise ValueError("n_trials must be positive")
    if target_sharpe <= 0.0:
        return None
    return (expected_max_sharpe(n_trials, 1.0) / target_sharpe) ** 2


HAIRCUT_METHODS = ("bonferroni", "holm", "bhy")

#: McLean & Pontiff (2016) average decay of the long-short returns of 97 published US equity
#: predictors, as a fraction of the in-sample return: lower after the original sample ends
#: ("out_of_sample", the statistical-bias part) and lower after publication ("post_publication").
MCLEAN_PONTIFF_DECAY = {"out_of_sample": 0.26, "post_publication": 0.58}


def _check_method(method: str) -> None:
    if method not in HAIRCUT_METHODS:
        raise ValueError(f"method must be one of {', '.join(HAIRCUT_METHODS)}")


def _p_factor(n_tests: int, method: str, rank: int) -> float:
    """Multiplier of the single-test p-value of the ``rank``-th smallest of ``n_tests``."""
    if method == "bonferroni":
        return float(n_tests)
    if method == "holm":
        return float(n_tests - rank + 1)
    return n_tests * math.fsum(1.0 / j for j in range(1, n_tests + 1)) / rank


def _t_from_p(p: float, t: float) -> float:
    """``t``-statistic of a two-sided normal p-value.  An underflowed p-value (|t| > ~38) cannot be
    inverted; the multiplier is then immaterial next to the evidence, so ``t`` is kept."""
    if p >= 1.0:
        return 0.0
    if p <= 0.0:
        return t
    return -_NORMAL.inv_cdf(p / 2.0)


def haircut_t_stat(
    t_stat: float, n_tests: int, *, method: str = "bhy", rank: int = 1
) -> dict[str, float | str | None]:
    """Multiple-testing haircut of a t-statistic (Harvey & Liu 2015; Harvey, Liu & Zhu 2016).

    The single-test p-value ``2 * (1 - Phi(|t|))`` is multiplied for ``n_tests`` (``M``) tried
    strategies or factors, where this one has the ``rank``-th smallest p-value (1 = best, the usual
    case for a selected one): Bonferroni ``M p``, Holm ``(M - rank + 1) p`` and
    Benjamini-Hochberg-Yekutieli ``M c(M) p / rank`` with ``c(M) = sum 1/j``, each capped at 1.
    The adjusted p-value maps back to ``adjusted_t_stat`` and ``haircut = 1 - adjusted / t``.
    ``adjusted_t_stat`` is 0 when the adjusted p-value reaches 1; the adjusted fields are ``None``
    for ``t_stat <= 0``.  Normal test statistics are assumed.  For a whole table of p-values use
    :func:`adjust_p_values`; for the hurdle a new factor must clear use :func:`t_stat_hurdle`.
    """
    _check_method(method)
    if n_tests < 1 or not 1 <= rank <= n_tests:
        raise ValueError("need n_tests >= 1 and 1 <= rank <= n_tests")
    p = 2.0 * _NORMAL.cdf(-abs(t_stat))
    adjusted_p = min(1.0, p * _p_factor(n_tests, method, rank))
    out: dict[str, float | str | None] = {
        "t_stat": t_stat,
        "p_value": p,
        "adjusted_p_value": adjusted_p,
        "adjusted_t_stat": None,
        "haircut": None,
        "method": method,
    }
    if t_stat > 0.0:
        t_adj = _t_from_p(adjusted_p, t_stat)
        out["adjusted_t_stat"] = t_adj
        out["haircut"] = 1.0 - t_adj / t_stat
    return out


def haircut_sharpe(
    sr: float, n_obs: int, n_tests: int, *, method: str = "bhy", rank: int = 1
) -> dict[str, float | str | None]:
    """Haircut Sharpe ratio (Harvey & Liu 2015, "Backtesting", *J. Portfolio Management* 42(1)).

    The Sharpe ratio ``sr`` (non-annualised, per observation) has t-statistic ``sr * sqrt(n_obs)``;
    :func:`haircut_t_stat` adjusts its p-value for ``n_tests`` tried strategies (Bonferroni, Holm or
    BHY, ``rank`` = 1 for the best) and the adjusted Sharpe is ``t_adj / sqrt(n_obs)``;
    ``haircut = 1 - adjusted / sr``.  Normal returns are assumed (no skew/kurtosis correction),
    and the adjusted Sharpe is ``0`` when the adjusted p-value reaches 1.  Returns ``sharpe``,
    ``t_stat``, ``p_value``, ``adjusted_p_value``, ``adjusted_sharpe``, ``haircut``, ``method``;
    the Sharpe fields are ``None`` for ``sr <= 0``.
    """
    _check_method(method)
    if n_obs < 2 or n_tests < 1 or not 1 <= rank <= n_tests:
        raise ValueError("need n_obs >= 2 and 1 <= rank <= n_tests")
    root = math.sqrt(n_obs)
    h = haircut_t_stat(sr * root, n_tests, method=method, rank=rank)
    t_adj = h["adjusted_t_stat"]
    return {
        "sharpe": sr,
        "t_stat": h["t_stat"],
        "p_value": h["p_value"],
        "adjusted_p_value": h["adjusted_p_value"],
        "adjusted_sharpe": None if t_adj is None else t_adj / root,  # type: ignore[operator]
        "haircut": h["haircut"],
        "method": method,
    }


def t_stat_hurdle(
    n_tests: int, *, method: str = "bhy", alpha: float = 0.05, rank: int = 1
) -> float:
    """Two-sided t-statistic a result must exceed at significance ``alpha`` among ``n_tests``.

    The single-test p-value that the multiplier of :func:`haircut_t_stat` brings to ``alpha``,
    ``alpha / factor``, mapped to a t-statistic with the normal quantile.  Bonferroni with
    ``n_tests = 316`` published factors gives the 3.78 of Harvey, Liu & Zhu (2016, *Review of
    Financial Studies* 29(1)); one test gives 1.96.  Holm and BHY depend on the ``rank`` of the
    result (for BHY, the number of results that pass: ``rank = 1`` is the strictest hurdle, a
    larger rank lowers it); the paper's own BHY hurdles are implied by its sample of t-statistics
    and are not reproduced by this closed form.
    """
    _check_method(method)
    _check_open_unit(alpha, "alpha")
    if n_tests < 1 or not 1 <= rank <= n_tests:
        raise ValueError("need n_tests >= 1 and 1 <= rank <= n_tests")
    return -_NORMAL.inv_cdf(min(1.0, alpha / _p_factor(n_tests, method, rank)) / 2.0)


def adjust_p_values(p_values: Sequence[float], method: str = "bhy") -> list[float]:
    """Multiple-testing adjusted p-values in input order (Harvey, Liu & Zhu 2016, section 3.4).

    ``bonferroni``: ``min(1, M p)``.  ``holm`` (step-down, family-wise error): the running maximum
    over the ascending p-values of ``min(1, (M - b + 1) p_(b))``.  ``bhy`` (Benjamini-Hochberg-
    Yekutieli step-up, false discovery rate under any dependence): the running minimum, from the
    largest p-value down, of ``min(1, M c(M) p_(b) / b)`` with ``c(M) = sum 1/j``.  A hypothesis is
    rejected at level ``alpha`` exactly when its adjusted p-value is at most ``alpha``
    (:func:`multiple_testing_discoveries`).  Unlike the single-strategy ``rank`` option of
    :func:`haircut_t_stat`, these are the monotone sequential adjustments of the whole table.
    """
    _check_method(method)
    ps = [float(p) for p in p_values]
    if any(not 0.0 <= p <= 1.0 for p in ps):
        raise ValueError("p-values must lie in [0, 1]")
    m = len(ps)
    order = sorted(range(m), key=ps.__getitem__)
    adjusted = [0.0] * m
    if method == "bonferroni":
        return [min(1.0, m * p) for p in ps]
    if method == "holm":
        running = 0.0
        for b, i in enumerate(order, start=1):
            running = max(running, min(1.0, (m - b + 1) * ps[i]))
            adjusted[i] = running
        return adjusted
    c = math.fsum(1.0 / j for j in range(1, m + 1))
    running = 1.0
    for b in range(m, 0, -1):
        i = order[b - 1]
        running = min(running, min(1.0, m * c * ps[i] / b))
        adjusted[i] = running
    return adjusted


def multiple_testing_discoveries(
    p_values: Sequence[float], alpha: float = 0.05, method: str = "bhy"
) -> list[bool]:
    """``True`` where a hypothesis is rejected at ``alpha`` after the multiple-testing adjustment.

    Harvey, Liu & Zhu (2016) apply Bonferroni (single step), Holm (step-down) and BHY (step-up) to
    ten t-statistics and discover three, four and six of them at 5%; see :func:`adjust_p_values`.
    """
    _check_open_unit(alpha, "alpha")
    return [p <= alpha for p in adjust_p_values(p_values, method)]


def post_publication_decay(
    estimate: float, stage: str = "post_publication", decay: float | None = None
) -> float:
    """A documented *prior* for how much of an in-sample anomaly return survives.

    Returns ``estimate * (1 - decay)``.  McLean & Pontiff (2016, *Journal of Finance* 71(1),
    "Does academic research destroy stock return predictability?") study 97 cross-sectional
    predictors of US stock returns and find portfolio returns about 26% lower outside the original
    sample (``stage="out_of_sample"``, the statistical-bias part) and about 58% lower after
    publication (``stage="post_publication"``).  :data:`MCLEAN_PONTIFF_DECAY` holds those averages
    as relayed by the CFA Institute digest of the paper.  They describe a sample of US equity
    anomalies, not a forecast for any strategy, market or period: use the result to temper an
    expectation (a Sharpe ratio or a mean return from a backtest or a paper), never as evidence,
    and pass ``decay`` (a fraction in [0, 1]) when you have a better prior.  Nothing in VietQuant
    applies it automatically.
    """
    if decay is None:
        if stage not in MCLEAN_PONTIFF_DECAY:
            raise ValueError(f"stage must be one of {', '.join(MCLEAN_PONTIFF_DECAY)}")
        decay = MCLEAN_PONTIFF_DECAY[stage]
    elif not 0.0 <= decay <= 1.0:
        raise ValueError("decay must lie in [0, 1]")
    return estimate * (1.0 - decay)


def bootstrap_sharpe_interval(
    returns: Sequence[float],
    *,
    n_boot: int,
    seed: int,
    alpha: float = 0.05,
    block: int = 1,
    periods_per_year: int = 252,
) -> tuple[float, float] | None:
    """Percentile CI of the annualized Sharpe under a stationary block bootstrap.

    ``block`` is the mean block length (geometric); ``block == 1`` is the iid bootstrap.
    """
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    if block < 1:
        raise ValueError("block must be positive")
    _check_open_unit(alpha, "alpha")
    n = len(returns)
    if n < 2:
        return None
    rng = random.Random(seed)
    restart = 1.0 / block
    estimates: list[float] = []
    for _ in range(n_boot):
        index = rng.randrange(n)
        sample = []
        for _ in range(n):
            sample.append(returns[index])
            index = rng.randrange(n) if rng.random() < restart else (index + 1) % n
        sharpe = sharpe_ratio(sample, periods_per_year)
        if sharpe is not None:
            estimates.append(sharpe)
    if not estimates:
        return None
    estimates.sort()
    return _quantile(estimates, alpha / 2.0), _quantile(estimates, 1.0 - alpha / 2.0)


# --------------------------------------------------------------------------- trades


#: A float remainder of a lot or a fill at most this fraction of the quantity just matched is
#: rounding noise (from lots rescaled by a corporate action), not an open position.
_DUST = 1e-12


class _Lot:
    """An open FIFO lot: ``fee`` is the entry fee per share, ``income`` the cash received per
    share while it was held (cash in lieu of a fraction of a share), ``moves`` the events it
    went through (see :func:`round_trips`)."""

    __slots__ = (
        "direction",
        "quantity",
        "price",
        "ts",
        "fee",
        "multiplier",
        "symbol",
        "income",
        "moves",
    )

    def __init__(
        self,
        direction: float,
        quantity: float,
        price: float,
        ts: int,
        fee: float,
        multiplier: float,
        symbol: str,
    ) -> None:
        self.direction = direction
        self.quantity = quantity
        self.price = price
        self.ts = ts
        self.fee = fee
        self.multiplier = multiplier
        self.symbol = symbol
        self.income = 0.0
        self.moves: tuple[tuple[str, int, float, float], ...] = ()


def round_trips(
    fills: Sequence[Mapping[str, object]], events: Sequence[Mapping[str, object]] = ()
) -> list[dict[str, object]]:
    """FIFO-pair fills into closed round trips, per symbol, long and short.

    Each fill is ``{ts_ns, symbol, side, quantity, price, fee}`` plus an optional contract
    ``multiplier`` (default 1) that converts price differences into cash.  ``side`` is a
    ``Side`` or its string value.  Fees are apportioned to lots by quantity and deducted
    from ``pnl``.  Quantity still open at the end is not reported.  Each trip names the
    ``symbol`` it closed in and the ``entry_symbol`` its lot was opened in.  Its ``moves`` are
    the events (below) the lot went through, each ``(symbol, ts_ns, factor, cash)``: the lot was
    held in ``symbol`` until ``ts_ns``, a price before it times ``factor`` is per share after
    it, and ``cash`` per share after it was paid then.

    Fills alone pair wrongly once a position changed without a fill (a seeded position, a
    split, bonus issue, ticker change, share exchange, rights subscription or reinvested
    dividend): pass those changes as ``events``, for a backtest
    ``BacktestResult.event_rows(instruments)``.  Each is
    ``{ts_ns, symbol, successor, before, after, price, cash}`` plus an optional ``multiplier``,
    in time order; an event happens before the fills of its timestamp.

    * ``before`` shares of ``symbol`` became ``after`` shares of ``successor`` (``symbol``
      itself for a split or bonus).  Every open lot of ``symbol`` is rescaled by the effective
      ratio ``after / before`` (a fraction paid in cash leaves no remainder) at the same cost,
      entry time and entry fees, and moves to ``successor``: onto its lots in entry-time order,
      or closing its opposite lots at the moved lots' cost per share at the event's time.
      ``cash`` paid for a fraction of a share (cash in lieu) is part of the ``pnl`` of the trips
      that later close those lots; with nothing whole left (``after`` 0) the lots close at that
      cash.
    * ``before`` 0: ``after`` shares of ``successor`` (negative: a short) were added at
      ``price`` without a fee, as a fill would add them.

    Over a run that ends flat, the trips' ``pnl`` then adds up to the account's P&L (against
    the initial equity, which includes the cost of seeded positions) less cash dividends,
    rights sold, financing and external cash flows.
    """
    lots: dict[str, deque[_Lot]] = {}
    trips: list[dict[str, object]] = []
    pending = sorted(events, key=lambda e: int(e["ts_ns"]))  # type: ignore[call-overload]
    k = 0
    for fill in fills:
        ts = int(fill["ts_ns"])  # type: ignore[call-overload]
        while k < len(pending) and int(pending[k]["ts_ns"]) <= ts:  # type: ignore[call-overload]
            _apply_event(lots, trips, pending[k])
            k += 1
        quantity = float(fill["quantity"])  # type: ignore[arg-type]
        fee_unit = float(fill.get("fee", 0.0)) / quantity if quantity else 0.0  # type: ignore[arg-type]
        direction = (
            1.0 if str(getattr(fill["side"], "value", fill["side"])).lower() == _BUY else -1.0
        )
        _book(
            lots,
            trips,
            str(fill["symbol"]),
            _Lot(
                direction,
                quantity,
                float(fill["price"]),  # type: ignore[arg-type]
                ts,
                fee_unit,
                _multiplier(fill),
                str(fill["symbol"]),
            ),
            ts,
        )
    for event in pending[k:]:
        _apply_event(lots, trips, event)
    return trips


def _book(
    lots: dict[str, deque[_Lot]],
    trips: list[dict[str, object]],
    symbol: str,
    new: _Lot,
    at: int,
) -> None:
    """Close ``symbol``'s opposite lots FIFO against ``new`` at time ``at`` (at its price, its
    fee per share and its income per share as the exit's), then queue what is left of it."""
    queue = lots.setdefault(symbol, deque())
    quantity = new.quantity
    while new.quantity > _DUST * quantity and queue and queue[0].direction != new.direction:
        lot = queue[0]
        matched = min(new.quantity, lot.quantity)
        trips.append(_trip(symbol, lot, matched, new, at))
        lot.quantity -= matched
        new.quantity -= matched
        if lot.quantity <= _DUST * matched:
            queue.popleft()
    if new.quantity > _DUST * quantity:
        queue.append(new)


def _apply_event(
    lots: dict[str, deque[_Lot]], trips: list[dict[str, object]], event: Mapping[str, object]
) -> None:
    ts = int(event["ts_ns"])  # type: ignore[call-overload]
    symbol = str(event["symbol"])
    successor = str(event.get("successor", symbol))
    before = float(event["before"])  # type: ignore[arg-type]
    after = float(event["after"])  # type: ignore[arg-type]
    cash = float(event.get("cash", 0.0))  # type: ignore[arg-type]
    if before == 0.0:  # shares bought from cash
        if after:
            price = float(event["price"])  # type: ignore[arg-type]
            direction = 1.0 if after > 0 else -1.0
            added = _Lot(direction, abs(after), price, ts, 0.0, _multiplier(event), successor)
            _book(lots, trips, successor, added, ts)
        return
    moved = lots.pop(symbol, None)
    if not moved:
        return
    per_share = cash / abs(before)  # cash in lieu per share before the event
    if after == 0.0:  # every share was paid in cash
        for lot in moved:
            exit_price = lot.direction * per_share / lot.multiplier
            paid = _Lot(0.0, 0.0, exit_price, ts, 0.0, 1.0, "")
            trips.append(_trip(symbol, lot, lot.quantity, paid, ts))
        return
    ratio = abs(after / before)
    for lot in moved:
        lot.moves = (*lot.moves, (symbol, ts, 1.0 / ratio, per_share / ratio))
        lot.income = (lot.income + per_share) / ratio
        lot.quantity *= ratio
        lot.price /= ratio
        lot.fee /= ratio
        _book(lots, trips, successor, lot, ts)
    if successor != symbol:  # joined the successor's own lots: first in by entry time
        lots[successor] = deque(sorted(lots[successor], key=lambda lot: lot.ts))


def _multiplier(fill: Mapping[str, object]) -> float:
    multiplier = float(fill.get("multiplier", 1.0))  # type: ignore[arg-type]
    if not math.isfinite(multiplier) or multiplier <= 0.0:
        raise ValueError("multiplier must be positive and finite")
    return multiplier


def _trip(symbol: str, lot: _Lot, matched: float, exit_: _Lot, at: int) -> dict[str, object]:
    """``matched`` shares of ``lot`` closed at time ``at`` by ``exit_`` (its price, fee and
    income per share are the exit's)."""
    fees = (lot.fee + exit_.fee) * matched
    gross = (
        lot.direction * (exit_.price - lot.price) * matched * lot.multiplier
        + (lot.income + exit_.income) * matched
    )
    cost = lot.price * matched * lot.multiplier
    return {
        "symbol": symbol,
        "entry_symbol": lot.symbol,
        "direction": "long" if lot.direction > 0 else "short",
        "quantity": matched,
        "entry_ts_ns": lot.ts,
        "exit_ts_ns": at,
        "entry_price": lot.price,
        "exit_price": exit_.price,
        "fees": fees,
        "pnl": gross - fees,
        "return": (gross - fees) / cost if cost else 0.0,
        "moves": lot.moves,
    }


def trade_statistics(trips: Sequence[Mapping[str, object]]) -> dict[str, float | int | None]:
    """Aggregate :func:`round_trips` output; undefined ratios are ``None``."""
    pnls = [float(t["pnl"]) for t in trips]  # type: ignore[arg-type]
    wins = [p for p in pnls if p > 0.0]
    losses = [p for p in pnls if p < 0.0]
    gross_loss = -math.fsum(losses)
    holds = [int(t["exit_ts_ns"]) - int(t["entry_ts_ns"]) for t in trips]  # type: ignore[call-overload]
    return {
        "trades": len(pnls),
        "total_pnl": math.fsum(pnls),
        "win_rate": len(wins) / len(pnls) if pnls else None,
        "avg_win": _mean(wins) if wins else None,
        "avg_loss": _mean(losses) if losses else None,
        "profit_factor": math.fsum(wins) / gross_loss if gross_loss > 0.0 else None,
        "expectancy": _mean(pnls) if pnls else None,
        "avg_holding_ns": _mean(holds) if holds else None,
    }


def turnover(fills: Sequence[Mapping[str, object]], equity: Sequence[float]) -> float | None:
    """Traded notional (price × quantity × multiplier) over average equity; one-way."""
    if not equity:
        return None
    average = _mean(equity)
    if average <= 0.0:
        return None
    notional = math.fsum(
        abs(float(f["quantity"])) * float(f["price"]) * _multiplier(f)  # type: ignore[arg-type]
        for f in fills
    )
    return notional / average


# --------------------------------------------------------------------------- summary


def performance_summary(
    ts_ns: Sequence[int],
    equity: Sequence[float],
    benchmark: Sequence[float] | None = None,
    *,
    periods_per_year: int | None = None,
    risk_free: float | Sequence[float] = 0.0,
    extended: bool = False,
) -> dict[str, float | int | None]:
    """Headline statistics for an equity curve, optionally versus a benchmark equity curve.

    ``periods_per_year`` of ``None`` is :func:`resolve_periods_per_year` of ``ts_ns`` (52 for
    weekly bars, 12 for monthly, 252 for daily, also on every day of the week since an equity
    curve does not say whether its bars are real); stamps that are not nanoseconds since 1970,
    such as bar numbers, get 252.  Either case emits its warning as a :class:`UserWarning`.
    Sharpe and Sortino subtract an annual scalar divided by ``periods_per_year`` or one
    simple risk-free return per period, and alpha is Jensen's alpha on the strategy and
    benchmark returns in excess of the same rate (:func:`beta_alpha`). Other headline metrics
    use the original equity curve.
    ``extended=True`` adds ulcer index, UPI, tail ratio, gain-to-pain, payoff and win/loss ratio,
    longest win/loss streaks, discrete and continuous Kelly, recovery factor, risk of ruin
    (50% loss), adjusted Sortino, average drawdown, omega and stability (and, with a
    benchmark, up/down capture), all computed from the period returns.
    """
    _check_series(ts_ns, equity)
    if benchmark is not None and len(benchmark) != len(equity):
        raise ValueError("benchmark must match equity length")
    if not equity:
        raise ValueError("equity must not be empty")
    if periods_per_year is None:
        periods_per_year = warn_annualization(resolve_periods_per_year(ts_ns))
    returns = simple_returns(equity)
    excess = _excess_over(returns, risk_free, periods_per_year)
    depth = max_drawdown(equity)[0]
    summary: dict[str, float | int | None] = {
        "total_return": equity[-1] / equity[0] - 1.0,
        "cagr": annualized_return(returns, periods_per_year),
        "volatility": annualized_volatility(returns, periods_per_year),
        "sharpe": _sharpe_of(excess, periods_per_year),
        "sortino": _sortino_of(excess, periods_per_year),
        "calmar": calmar_ratio(returns, periods_per_year),
        "max_drawdown": depth,
        "max_drawdown_duration": _max_drawdown_duration(equity),
        "var_95": value_at_risk(returns, 0.95),
        "cvar_95": conditional_value_at_risk(returns, 0.95),
        "skew": skewness(returns),
        "kurtosis": excess_kurtosis(returns),
        "hit_rate": sum(r > 0.0 for r in returns) / len(returns) if returns else None,
        "best_period": max(returns) if returns else None,
        "worst_period": min(returns) if returns else None,
        "periods": len(returns),
    }
    if benchmark is not None:
        summary.update(_benchmark_stats(returns, benchmark, periods_per_year, risk_free))
    if extended:
        if not isinstance(risk_free, int | float):
            raise ValueError("extended performance statistics require a scalar annual risk_free")
        summary.update(_extended_stats(returns, equity, periods_per_year, risk_free))
        if benchmark is not None:
            bench_returns = simple_returns(benchmark)
            summary["up_capture"] = up_capture(returns, bench_returns)
            summary["down_capture"] = down_capture(returns, bench_returns)
    return summary


def _extended_stats(
    returns: Sequence[float], equity: Sequence[float], periods_per_year: int, risk_free: float
) -> dict[str, float | int | None]:
    return {
        "ulcer_index": ulcer_index(returns),
        "upi": ulcer_performance_index(returns, periods_per_year, risk_free),
        "tail_ratio": tail_ratio(returns),
        "gain_to_pain": gain_to_pain(returns),
        "payoff_ratio": payoff_ratio(returns),
        "win_loss_ratio": win_loss_ratio(returns),
        "max_consecutive_wins": consecutive_wins(returns),
        "max_consecutive_losses": consecutive_losses(returns),
        "kelly": kelly_criterion(returns, "discrete"),
        "kelly_continuous": kelly_criterion(returns, "continuous"),
        "recovery_factor": recovery_factor(returns),
        "risk_of_ruin": risk_of_ruin(returns),
        "adjusted_sortino": adjusted_sortino(returns, periods_per_year, risk_free),
        "average_drawdown": average_drawdown(equity),
        "omega": omega_ratio(returns),
        "stability": stability_of_timeseries(returns),
    }


def _benchmark_stats(
    returns: Sequence[float],
    benchmark: Sequence[float],
    periods_per_year: int,
    risk_free: float | Sequence[float],
) -> dict[str, float | None]:
    bench_returns = simple_returns(benchmark)
    fit = beta_alpha(returns, bench_returns, periods_per_year, risk_free)
    return {
        "beta": fit[0] if fit else None,
        "alpha": fit[1] if fit else None,
        "tracking_error": tracking_error(returns, bench_returns, periods_per_year),
        "information_ratio": information_ratio(returns, bench_returns, periods_per_year),
        "correlation": _pearson(returns, bench_returns),
        "benchmark_return": benchmark[-1] / benchmark[0] - 1.0,
    }


# --------------------------------------------------------------------------- factor tools


def _average_ranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and values[order[end + 1]] == values[order[start]]:
            end += 1
        for idx in order[start : end + 1]:
            ranks[idx] = (start + end) / 2.0 + 1.0
        start = end + 1
    return ranks


def rank_ic(factor: Mapping[str, float], forward: Mapping[str, float]) -> float | None:
    """Spearman rank correlation (average ranks for ties) over the common symbols."""
    symbols = sorted(factor.keys() & forward.keys())
    if len(symbols) < 2:
        return None
    return _pearson(
        _average_ranks([factor[s] for s in symbols]),
        _average_ranks([forward[s] for s in symbols]),
    )


def information_coefficients(
    factor_by_ts: Mapping[int, Mapping[str, float]],
    forward_by_ts: Mapping[int, Mapping[str, float]],
) -> list[tuple[int, float]]:
    """Per-timestamp rank IC in time order, omitting timestamps where it is undefined."""
    out: list[tuple[int, float]] = []
    for ts in sorted(factor_by_ts.keys() & forward_by_ts.keys()):
        ic = rank_ic(factor_by_ts[ts], forward_by_ts[ts])
        if ic is not None:
            out.append((ts, ic))
    return out


def quantile_returns(
    factor_by_ts: Mapping[int, Mapping[str, float]],
    forward_by_ts: Mapping[int, Mapping[str, float]],
    quantiles: int = 5,
) -> list[float]:
    """Mean forward return per factor quantile (index 0 = lowest), averaged over timestamps.

    Timestamps with fewer common symbols than ``quantiles`` are skipped; the result is
    empty when none qualify.
    """
    if quantiles < 2:
        raise ValueError("quantiles must be at least 2")
    sums = [0.0] * quantiles
    used = 0
    for ts in sorted(factor_by_ts.keys() & forward_by_ts.keys()):
        factor, forward = factor_by_ts[ts], forward_by_ts[ts]
        symbols = sorted(factor.keys() & forward.keys(), key=lambda s: (factor[s], s))
        if len(symbols) < quantiles:
            continue
        buckets: list[list[float]] = [[] for _ in range(quantiles)]
        for rank, symbol in enumerate(symbols):
            buckets[rank * quantiles // len(symbols)].append(forward[symbol])
        for i, bucket in enumerate(buckets):
            sums[i] += _mean(bucket)
        used += 1
    return [total / used for total in sums] if used else []


def forward_returns(
    prices_by_symbol: Mapping[str, tuple[Sequence[int], Sequence[float]]], horizon: int
) -> dict[int, dict[str, float]]:
    """``price[i + horizon] / price[i] - 1`` keyed by the decision timestamp ``ts[i]``."""
    if horizon < 1:
        raise ValueError("horizon must be positive")
    out: dict[int, dict[str, float]] = {}
    for symbol, (stamps, prices) in prices_by_symbol.items():
        _check_series(stamps, prices)
        for i in range(len(prices) - horizon):
            if prices[i] > 0.0:
                out.setdefault(stamps[i], {})[symbol] = prices[i + horizon] / prices[i] - 1.0
    return out


# --------------------------------------------------------------------------- extended risk metrics


def equity_from_returns(returns: Sequence[float], start: float = 1.0) -> list[float]:
    """Compounded wealth path ``[start, start*(1+r0), ...]`` (one element more than ``returns``)."""
    equity = [float(start)]
    for r in returns:
        equity.append(equity[-1] * (1.0 + r))
    return equity


def _underwater(returns: Sequence[float]) -> list[float]:
    """Drawdowns (``<= 0``) after each return; the implicit start value 1.0 is the first peak."""
    return drawdown_series(equity_from_returns(returns))[1:]


def ulcer_index(returns: Sequence[float]) -> float | None:
    """Root-mean-square drawdown ``sqrt(mean(dd_t^2))`` of the compounded path, as a fraction.

    The wealth path starts at 1.0, so a series that falls 10% on the first period and stays there
    has an ulcer index of exactly 0.10.  ``None`` for empty input.
    """
    if not returns:
        return None
    dd = _underwater(returns)
    return math.sqrt(math.fsum(d * d for d in dd) / len(dd))


def ulcer_performance_index(
    returns: Sequence[float], periods_per_year: int = 252, risk_free: float = 0.0
) -> float | None:
    """Martin ratio: ``(CAGR - risk_free) / ulcer_index``; ``None`` if undefined or no drawdown."""
    cagr = annualized_return(returns, periods_per_year)
    ulcer = ulcer_index(returns)
    if cagr is None or ulcer is None or ulcer <= _FLAT:
        return None
    return (cagr - risk_free) / ulcer


def tail_ratio(returns: Sequence[float], level: float = 0.95) -> float | None:
    """``|q(level)| / |q(1 - level)|`` of the return distribution (1.0 for a symmetric sample)."""
    _check_open_unit(level, "level")
    if not returns:
        return None
    ordered = sorted(_finite(returns, "returns"))
    lower = abs(_quantile(ordered, 1.0 - level))
    return None if lower <= _FLAT * _FLAT else abs(_quantile(ordered, level)) / lower


def gain_to_pain(returns: Sequence[float]) -> float | None:
    """Schwager's gain-to-pain: ``sum(returns) / |sum of negative returns|``."""
    _finite(returns, "returns")
    pain = -math.fsum(r for r in returns if r < 0.0)
    return None if pain <= 0.0 else math.fsum(returns) / pain


def payoff_ratio(returns: Sequence[float]) -> float | None:
    """Average win divided by the absolute average loss (zeros are neither)."""
    _finite(returns, "returns")
    wins = [r for r in returns if r > 0.0]
    losses = [r for r in returns if r < 0.0]
    if not wins or not losses:
        return None
    return _mean(wins) / abs(_mean(losses))


def win_loss_ratio(returns: Sequence[float]) -> float | None:
    """Number of winning periods divided by the number of losing periods."""
    _finite(returns, "returns")
    losses = sum(1 for r in returns if r < 0.0)
    return None if losses == 0 else sum(1 for r in returns if r > 0.0) / losses


def _longest_run(returns: Sequence[float], wins: bool) -> int:
    best = current = 0
    for r in returns:
        current = current + 1 if (r > 0.0 if wins else r < 0.0) else 0
        best = max(best, current)
    return best


def consecutive_wins(returns: Sequence[float]) -> int:
    """Longest run of strictly positive returns."""
    return _longest_run(returns, True)


def consecutive_losses(returns: Sequence[float]) -> int:
    """Longest run of strictly negative returns."""
    return _longest_run(returns, False)


def kelly_criterion(returns: Sequence[float], method: str = "discrete") -> float | None:
    """Kelly fraction of capital to risk per period.

    ``"discrete"``: ``p - (1 - p) / b`` with ``p`` the share of winning periods among decided
    ones and ``b`` the :func:`payoff_ratio`.  ``"continuous"``: ``mean / variance`` of the
    returns (growth-optimal leverage of a Gaussian bet, sample variance).  Negative values mean
    the edge is negative; the result is not capped.
    """
    if method not in ("discrete", "continuous"):
        raise ValueError("method must be 'discrete' or 'continuous'")
    if method == "continuous":
        std = _std(returns)
        return None if std is None else _mean(returns) / (std * std)
    wins = sum(1 for r in returns if r > 0.0)
    losses = sum(1 for r in returns if r < 0.0)
    b = payoff_ratio(returns)
    if b is None:
        return None
    p = wins / (wins + losses)
    return p - (1.0 - p) / b


def recovery_factor(returns: Sequence[float]) -> float | None:
    """Total compounded return divided by the absolute maximum drawdown."""
    if not returns:
        return None
    equity = equity_from_returns(returns)
    depth = max_drawdown(equity)[0]
    return None if depth == 0.0 else (equity[-1] - 1.0) / abs(depth)


def risk_of_ruin(returns: Sequence[float], ruin: float = 0.5) -> float | None:
    """Probability that wealth *ever* falls ``ruin`` (fraction) below its start.

    Diffusion approximation on log returns with drift ``m`` and variance ``s2`` per period:
    ``exp(-2 m L / s2)`` for ``m > 0``, where ``L = -ln(1 - ruin)``; 1.0 if ``m <= 0``.  An
    infinite-horizon estimate; use :func:`montecarlo` for a finite horizon or fat tails.
    """
    _check_open_unit(ruin, "ruin")
    if len(returns) < 2:
        return None
    if any(r <= -1.0 for r in returns):
        return 1.0
    logs = [math.log1p(r) for r in returns]
    std = _std(logs)
    mean = _mean(logs)
    if mean <= 0.0:
        return 1.0
    if std is None:
        return 0.0
    return min(1.0, math.exp(2.0 * mean * math.log(1.0 - ruin) / (std * std)))


def adjusted_sortino(
    returns: Sequence[float], periods_per_year: int = 252, risk_free: float = 0.0
) -> float | None:
    """Sortino divided by ``sqrt(2)`` (Jack Schwager's adjustment for comparability to Sharpe)."""
    value = sortino_ratio(returns, periods_per_year, risk_free)
    return None if value is None else value / math.sqrt(2.0)


@dataclass(frozen=True, slots=True)
class Drawdown:
    """One drawdown episode of an equity curve (indices into the curve).

    ``start`` is the peak, ``valley`` the lowest point, ``end`` the first index at or above the
    peak again (``None`` while unrecovered).  ``depth`` is the fractional loss (``<= 0``),
    ``bars_down = valley - start`` and ``bars_recovery = end - valley`` (``None`` if unrecovered).
    """

    start: int
    valley: int
    end: int | None
    depth: float
    bars_down: int
    bars_recovery: int | None

    @property
    def length(self) -> int | None:
        """Peak-to-recovery bars, or ``None`` while the drawdown is still open."""
        return None if self.end is None else self.end - self.start


def drawdown_records(equity: Sequence[float]) -> list[Drawdown]:
    """Every drawdown episode of ``equity`` in time order (vectorbt-style drawdown records)."""
    records: list[Drawdown] = []
    peak = 0
    valley = 0
    for i in range(1, len(equity)):
        if equity[i] >= equity[peak]:
            if valley != peak:
                depth = equity[valley] / equity[peak] - 1.0
                records.append(Drawdown(peak, valley, i, depth, valley - peak, i - valley))
            peak = valley = i
        elif equity[i] < equity[valley] or valley == peak:
            valley = i
    if valley != peak:
        depth = equity[valley] / equity[peak] - 1.0
        records.append(Drawdown(peak, valley, None, depth, valley - peak, None))
    return records


def average_drawdown(equity: Sequence[float]) -> float | None:
    """Mean depth (``<= 0``) of the drawdown episodes; ``0.0`` if there are none."""
    if not equity:
        return None
    records = drawdown_records(equity)
    return _mean([d.depth for d in records]) if records else 0.0


def sqn(trade_returns: Sequence[float], max_trades: int | None = None) -> float | None:
    """Van Tharp's system quality number ``sqrt(N) * mean / std`` of per-trade results.

    ``max_trades`` caps ``N`` in the square root (Tharp suggests 100) so long histories do not
    inflate the score.
    """
    n = len(trade_returns)
    std = _std(trade_returns)
    if std is None:
        return None
    if max_trades is not None:
        n = min(n, max_trades)
    return math.sqrt(n) * _mean(trade_returns) / std


def edge_ratio(
    mae: Sequence[float], mfe: Sequence[float], norm: Sequence[float] | None = None
) -> float | None:
    """E-ratio: average maximum favourable excursion over average maximum adverse excursion.

    Excursions are non-negative.  ``norm`` (for example the entry ATR of each trade) divides each
    trade's excursions first so volatile and quiet trades weigh the same.  Above 1 means price
    tends to move more in your favour than against you after entry.
    """
    if len(mae) != len(mfe) or (norm is not None and len(norm) != len(mae)):
        raise ValueError("mae, mfe and norm must have equal length")
    if not mae:
        return None
    scale = norm if norm is not None else [1.0] * len(mae)
    if any(s <= 0.0 for s in scale):
        raise ValueError("norm must be positive")
    adverse = _mean([a / s for a, s in zip(mae, scale, strict=True)])
    favourable = _mean([f / s for f, s in zip(mfe, scale, strict=True)])
    return None if adverse <= 0.0 else favourable / adverse


def omega_ratio(returns: Sequence[float], threshold: float = 0.0) -> float | None:
    """Keating-Shadwick omega: ``sum(max(r - t, 0)) / sum(max(t - r, 0))`` (per-period ``t``)."""
    _finite(returns, "returns")
    gains = math.fsum(max(r - threshold, 0.0) for r in returns)
    losses = math.fsum(max(threshold - r, 0.0) for r in returns)
    return None if losses <= 0.0 else gains / losses


def stability_of_timeseries(returns: Sequence[float]) -> float | None:
    """R-squared of cumulative log wealth against time (1 = perfectly steady compounding)."""
    if len(returns) < 3:
        return None
    _finite(returns, "returns")
    if any(r <= -1.0 for r in returns):
        return None
    cumulative = list(itertools.accumulate(math.log1p(r) for r in returns))
    corr = _pearson(list(range(len(cumulative))), cumulative)
    return None if corr is None else corr * corr


# --------------------------------------------------------------------------- benchmark-relative


def _geometric_mean_return(returns: Sequence[float]) -> float:
    return math.exp(math.fsum(math.log1p(r) for r in returns) / len(returns)) - 1.0


def _capture(returns: Sequence[float], benchmark: Sequence[float], up: bool) -> float | None:
    _check_paired(returns, benchmark)
    _finite(returns, "returns")
    _finite(benchmark, "benchmark")
    pairs = [
        (r, b) for r, b in zip(returns, benchmark, strict=True) if (b > 0.0 if up else b < 0.0)
    ]
    if not pairs:
        return None
    bench = _geometric_mean_return([b for _, b in pairs])
    return None if abs(bench) <= _FLAT else _geometric_mean_return([r for r, _ in pairs]) / bench


def up_capture(returns: Sequence[float], benchmark_returns: Sequence[float]) -> float | None:
    """Per-period geometric mean return in benchmark-up periods over the benchmark's own.

    Morningstar's definition.  empyrical divides *annualised* returns of the same periods instead,
    which for ~252 selected periods is close to a ratio of cumulative returns and differs a lot.
    """
    return _capture(returns, benchmark_returns, True)


def down_capture(returns: Sequence[float], benchmark_returns: Sequence[float]) -> float | None:
    """Per-period geometric mean return in benchmark-down periods over the benchmark's own
    (see :func:`up_capture` for how this differs from empyrical)."""
    return _capture(returns, benchmark_returns, False)


def up_down_capture(returns: Sequence[float], benchmark_returns: Sequence[float]) -> float | None:
    """``up_capture / down_capture``; above 1 the strategy captures more upside than downside."""
    up, down = up_capture(returns, benchmark_returns), down_capture(returns, benchmark_returns)
    return None if up is None or down is None or abs(down) <= _FLAT else up / down


def rolling_beta(
    returns: Sequence[float], benchmark_returns: Sequence[float], window: int
) -> list[float | None]:
    """OLS beta over each trailing ``window``; leading entries (and flat windows) are ``None``."""
    _check_paired(returns, benchmark_returns)
    if window < 2:
        raise ValueError("window must be at least 2")
    out: list[float | None] = [None] * len(returns)
    for end in range(window, len(returns) + 1):
        fit = beta_alpha(returns[end - window : end], benchmark_returns[end - window : end])
        out[end - 1] = None if fit is None else fit[0]
    return out


def rolling_alpha(
    returns: Sequence[float],
    benchmark_returns: Sequence[float],
    window: int,
    periods_per_year: int = 252,
) -> list[float | None]:
    """Annualized OLS alpha over each trailing ``window`` (see :func:`beta_alpha`)."""
    _check_paired(returns, benchmark_returns)
    if window < 2:
        raise ValueError("window must be at least 2")
    out: list[float | None] = [None] * len(returns)
    for end in range(window, len(returns) + 1):
        fit = beta_alpha(
            returns[end - window : end], benchmark_returns[end - window : end], periods_per_year
        )
        out[end - 1] = None if fit is None else fit[1]
    return out


# --------------------------------------------------------------------------- cash flows, calendar


def twr_returns(values: Sequence[float], cash_flows: Sequence[float] | None = None) -> list[float]:
    """Sub-period returns of a portfolio with external cash flows.

    ``values[i]`` is the portfolio value at the end of period ``i`` *including* the net external
    flow ``cash_flows[i]`` (deposit positive, withdrawal negative) made at that same instant.
    The return of period ``i >= 1`` is ``(values[i] - cash_flows[i]) / values[i-1] - 1``, so a
    deposit never counts as performance.  ``cash_flows[0]`` is the funding of the initial value.
    """
    flows = [0.0] * len(values) if cash_flows is None else list(cash_flows)
    if len(flows) != len(values):
        raise ValueError("values and cash_flows must have equal length")
    out: list[float] = []
    for i in range(1, len(values)):
        if values[i - 1] <= 0.0:
            raise ValueError("portfolio values must be positive")
        out.append((values[i] - flows[i]) / values[i - 1] - 1.0)
    return out


def time_weighted_return(
    values: Sequence[float], cash_flows: Sequence[float] | None = None
) -> float | None:
    """Chain-linked :func:`twr_returns`; ``None`` for fewer than 2 values."""
    if len(values) < 2:
        return None
    growth = 1.0
    for r in twr_returns(values, cash_flows):
        growth *= 1.0 + r
    return growth - 1.0


def sessions_per_year(calendar: Any, years: Iterable[int]) -> float:
    """Average number of trade dates (daily bars) per calendar year of ``calendar`` over
    ``years``.

    ``calendar`` is a :class:`vietquant.markets.base.TradingCalendar` (or any object with
    ``trade_dates(start, end)``, else ``trading_days(start, end)``).  Use it instead of a
    hard-coded 252, for example the Vietnamese calendar's own session count.  Trade dates, not
    trading days: a CME Globex calendar trades on Sunday evenings and holidays but books them on
    the next business day, so it has about 251 daily bars a year, not 312.
    """
    ys = list(years)
    if not ys:
        raise ValueError("years must not be empty")
    days = getattr(calendar, "trade_dates", None) or calendar.trading_days
    total = sum(len(days(date(y, 1, 1), date(y, 12, 31))) for y in ys)
    return total / len(ys)


def annualization_factor(calendar: Any, years: Iterable[int], bars_per_session: int = 1) -> int:
    """``periods_per_year`` for a calendar: rounded sessions per year times bars per session."""
    if bars_per_session < 1:
        raise ValueError("bars_per_session must be positive")
    return max(1, round(sessions_per_year(calendar, years) * bars_per_session))


#: Stamps that all fall before 1973 (ns since 1970) are not market times when they are under a
#: second apart, or under a day apart past the first week of 1970 or by a fraction of a second.
_FIRST_WEEK_NS = 7 * NS_PER_DAY
_YEAR_1973_NS = 94_694_400 * NS_PER_SECOND
#: Below this many gaps the most common gap, not the median one, is the bar spacing.
_SHORT_SAMPLE = 10
#: On a sample this long the returns a year it holds replace a count they miss by over 10%.
_LONG_SAMPLE_NS = 91 * NS_PER_DAY
_MEASURED_WINS = 0.1

#: Shown when the stamps cannot be nanoseconds since the epoch and the default is used.
NOT_NANOSECONDS_WARNING = (
    "The timestamps do not look like nanoseconds since 1970 (they all fall before 1973 and are "
    "less than a day apart: seconds, milliseconds, microseconds, day numbers or row numbers?), "
    "so Sharpe, volatility and CAGR are annualized with the default of 252 periods a year; pass "
    "nanosecond timestamps or periods_per_year."
)


def infer_periods_per_year(timestamps: Sequence[int], default: int = 252) -> int:
    """Periods per year of bars stamped in nanoseconds since 1970 (UTC): how many returns a year
    of such bars holds, the count that annualizes Sharpe ratios, volatility and CAGR.

    1. Stamps.  Duplicates are dropped and the rest sorted; fewer than two give ``default``.
       Stamps that all fall before 1973 and are under a second apart, or under a day apart
       after the first week of 1970 or by a gap that is not a whole number of seconds, count
       seconds, milliseconds, microseconds, days or rows, not nanoseconds (monthly epoch
       milliseconds are 2.6 "seconds" apart in the first hour of 1970): they give ``default``
       and :data:`NOT_NANOSECONDS_WARNING` as a :class:`UserWarning`.  Sub-second bars of
       later years are times.
    2. Spacing: the median gap between stamps; in a sample of fewer than ten gaps the most
       common gap, the smaller one on a tie (Friday, Monday and Tuesday are daily bars).
    3. The calendar count.  A spacing of 1.5 days or more: 52 for 5 to 9 days (weekly), 12 for
       27 to 33 days (monthly), otherwise the measured count of step 4.  Otherwise the sessions
       a year are 365 when Saturdays and Sundays (UTC) each hold at least half as many bars as
       an average weekday (a market that trades every day), else 252 (also a 5-day market with a
       few special weekend sessions); daily bars (a spacing of about a day) get the sessions a
       year, intraday bars the mean number of bars on a session day times the sessions a year,
       rounded.  Session days are cut in a quiet stretch of the 24-hour clock: of the three
       longest gaps between the times of day that hold bars, the cut that gives the fewest days
       (on a tie the longest gap, then the one that ends at the first bar's time of day), so a
       night, a lunch break or a session over midnight UTC stays inside one day; in a sample of
       three days or more the first and last day, which may be partial, are left out, and of
       two days the larger counts.  A missing bar's move is inside the next bar's return, so
       5-minute bars of a 4-hour session give ``48 * 252`` and ``44 * 252`` when one bar in
       twelve has no trade.
    4. The measured count: the returns a year the sample holds,
       ``(bars - 1) * 365.25 / days spanned``.  On a sample of 91 days or more it replaces the
       calendar count when the two differ by more than 10% in either direction: a file that
       lacks whole sessions (a stock that trades on 70% of the days, intraday bars of expiry
       days only, days lost to outages) has fewer returns than the calendar says, and the move
       over a missing session is inside the next return.  Complete daily, weekly, monthly and
       intraday data keep 252 or 365, 52, 12 and bars times sessions.
    """
    periods, warning = _inferred(timestamps, default)
    if warning is not None:
        warnings.warn(warning, UserWarning, stacklevel=2)
    return periods


def _inferred(timestamps: Sequence[int], default: int) -> tuple[int, str | None]:
    """:func:`infer_periods_per_year` and the warning that the stamps are not times."""
    day = NS_PER_DAY
    stamps = sorted(set(timestamps))
    if len(stamps) < 2:
        return default, None
    gaps = [b - a for a, b in zip(stamps, stamps[1:], strict=False)]
    if len(gaps) < _SHORT_SAMPLE:
        seen = Counter(gaps)
        gap = min(seen, key=lambda g: (-seen[g], g))
    else:
        gaps.sort()
        gap = gaps[len(gaps) // 2]
    if stamps[-1] < _YEAR_1973_NS and (
        gap < NS_PER_SECOND or (gap < day and (stamps[0] > _FIRST_WEEK_NS or gap % NS_PER_SECOND))
    ):
        return default, NOT_NANOSECONDS_WARNING
    span = stamps[-1] - stamps[0]
    measured = (len(stamps) - 1) * 365.25 * day / span  # the returns a year the sample holds
    if 2 * gap >= 3 * day:
        days = gap / day
        count = 52 if 5 <= days < 9 else 12 if 27 <= days < 33 else max(1, round(measured))
    else:
        sessions = 365 if _trades_every_day(stamps) else 252
        daily = gap >= day - 1
        count = sessions if daily else max(1, round(_bars_per_day(stamps) * sessions))
    if span >= _LONG_SAMPLE_NS and abs(measured / count - 1) > _MEASURED_WINS:
        return max(1, round(measured)), None
    return count, None


def _trades_every_day(stamps: Sequence[int]) -> bool:
    """Whether Saturdays and Sundays (UTC) each hold at least half as many bars as an average
    weekday: a 7-day market, not a 5-day one with a few special weekend sessions."""
    per_day = [0] * 7
    for t in stamps:
        per_day[(t // NS_PER_DAY + 3) % 7] += 1  # Monday is 0; 1970-01-01 was a Thursday
    weekday = sum(per_day[:5]) / 5
    return all(n > 0 and 2 * n >= weekday for n in per_day[5:])


def _bars_per_day(stamps: Sequence[int]) -> float:
    """Mean bars of a session day of intraday bars (sorted, distinct stamps), as step 6 of
    :func:`infer_periods_per_year` defines it.  Linear in the bars, plus a binary search per
    day for each of three candidate cuts."""
    day = NS_PER_DAY
    clock = sorted({t % day for t in stamps})
    first = stamps[0] % day
    # gaps of the 24-hour clock: (length, ends at the first bar's time of day, time it ends)
    quiet = sorted(
        (
            ((b - a) % day or day, b == first, b)
            for a, b in zip(clock[-1:] + clock[:-1], clock, strict=True)
        ),
        reverse=True,
    )[:3]
    best: list[int] = []
    for *_, cut in quiet:
        counts: list[int] = []
        i = 0
        while i < len(stamps):
            j = bisect_left(stamps, stamps[i] - (stamps[i] - cut) % day + day, i)
            counts.append(j - i)
            i = j
        if not best or len(counts) < len(best):
            best = counts
    inner = best[1:-1] or [max(best)]
    return sum(inner) / len(inner)


#: Shown when daily bars fall on every day of the week but are annualized with 252 periods
#: because the caller cannot tell real bars from synthetic ones (``synthetic=None``).
SEVEN_DAY_WARNING = (
    "Daily bars fall on every day of the week, but nothing says whether they are real, so "
    "Sharpe, volatility and CAGR are annualized with 252 periods a year. A market that trades "
    "every day needs periods_per_year=365; pass periods_per_year=252 for calendar-day "
    "synthetic bars to silence this warning."
)


@dataclass(frozen=True, slots=True)
class Annualization:
    """The ``periods_per_year`` a report annualizes with (:func:`resolve_periods_per_year`).

    ``inferred`` is ``False`` when the caller gave the value; ``warning`` is a sentence for the
    report's warnings, or ``None``."""

    periods_per_year: int
    inferred: bool
    warning: str | None = None


def resolve_periods_per_year(
    timestamps: Sequence[int],
    periods_per_year: int | None = None,
    *,
    synthetic: bool | None = None,
) -> Annualization:
    """The annualization of statistics on bars stamped ``timestamps`` (ns since the epoch).

    An explicit ``periods_per_year`` always wins.  Without one the value is
    :func:`infer_periods_per_year` of the stamps (12 monthly, 52 weekly, 252 for daily bars on
    weekdays, the bars present in a day times the sessions a year for intraday bars).  Daily
    bars of a market that trades every day depend on what the caller knows about the data:

    * ``synthetic=False``, real bars (a CSV, Parquet, SQL, lake or plugin source): 365, the
      year of a market that trades every day;
    * ``synthetic=True``, bars of :func:`vietquant.data.bars.synthetic_universe` or data
      derived from them, which are calendar days whose year is 252 bars by construction: 252;
    * ``None``, a caller that cannot tell (a bare series): 252 with :data:`SEVEN_DAY_WARNING`.

    Stamps that cannot be nanoseconds since 1970 give 252 with
    :data:`NOT_NANOSECONDS_WARNING`.  A caller without a report to show the warning in passes
    the result to :func:`warn_annualization`.
    """
    if periods_per_year is not None:
        if periods_per_year < 1:
            raise ValueError("periods_per_year must be a positive integer")
        return Annualization(periods_per_year, inferred=False)
    inferred, warning = _inferred(timestamps, 252)
    if warning is not None:
        return Annualization(inferred, inferred=True, warning=warning)
    if inferred != 365 or synthetic is False:
        return Annualization(inferred, inferred=True)
    return Annualization(252, inferred=True, warning=None if synthetic else SEVEN_DAY_WARNING)


def warn_annualization(clock: Annualization, *, stacklevel: int = 2) -> int:
    """``clock.periods_per_year``, after emitting ``clock.warning`` (if any) as a
    :class:`UserWarning`, for a caller that has no report to show it in.  ``stacklevel`` is the
    one :func:`warnings.warn` would take in the caller (2 names the caller's caller)."""
    if clock.warning is not None:
        warnings.warn(clock.warning, UserWarning, stacklevel=stacklevel + 1)
    return clock.periods_per_year


# --------------------------------------------------------------------------- Monte Carlo


def _distribution(values: Sequence[float]) -> dict[str, float] | None:
    if not values:
        return None
    ordered = sorted(values)
    mean = _mean(ordered)
    std = math.sqrt(math.fsum((v - mean) ** 2 for v in ordered) / (len(ordered) - 1))
    return {
        "mean": mean,
        "std": std if len(ordered) > 1 else 0.0,
        "p05": _quantile(ordered, 0.05),
        "p25": _quantile(ordered, 0.25),
        "p50": _quantile(ordered, 0.50),
        "p75": _quantile(ordered, 0.75),
        "p95": _quantile(ordered, 0.95),
    }


def montecarlo(
    returns: Sequence[float],
    sims: int = 1000,
    bust: float | None = -0.2,
    goal: float | None = 0.5,
    method: str = "iid",
    seed: int = 0,
    *,
    block: int | None = None,
    horizon: int | None = None,
    compound: bool = True,
    periods_per_year: int = 252,
) -> dict[str, object]:
    """Resample ``returns`` into ``sims`` paths of ``horizon`` periods and report path risk.

    ``method="iid"`` draws periods independently with replacement; ``"block"`` concatenates
    circular blocks of ``block`` consecutive periods (default ``round(sqrt(n))``) to keep serial
    dependence.  ``horizon`` defaults to ``len(returns)``.  A path is *bust* if its cumulative
    return reaches ``bust`` (a negative fraction, e.g. ``-0.2``) at any period and reaches the
    *goal* likewise; ``None`` disables a barrier.  ``compound=False`` accumulates returns
    additively (a plain random walk), which is what the gambler's-ruin closed form needs.

    Returns ``bust_probability``, ``goal_probability``, ``bust_first_probability`` (bust hit
    before the goal), ``goal_first_probability`` and, as ``{mean, std, p05, ..., p95}``
    dictionaries, ``final_return``, ``cagr``, ``sharpe`` and ``max_drawdown`` over the paths.
    Seeded: the same arguments always give the same result.
    """
    if sims < 1:
        raise ValueError("sims must be positive")
    if method not in ("iid", "block"):
        raise ValueError("method must be 'iid' or 'block'")
    if not returns:
        raise ValueError("returns must not be empty")
    if bust is not None and not bust < 0.0:
        raise ValueError("bust must be negative")
    if goal is not None and not goal > 0.0:
        raise ValueError("goal must be positive")
    n = len(returns)
    steps = n if horizon is None else horizon
    if steps < 1:
        raise ValueError("horizon must be positive")
    length = max(1, round(math.sqrt(n))) if block is None else block
    if method == "block" and not 1 <= length <= n:
        raise ValueError("block must be between 1 and len(returns)")
    rng = random.Random(seed)
    data = list(returns)
    busts = goals = bust_first = goal_first = 0
    finals: list[float] = []
    cagrs: list[float] = []
    sharpes: list[float] = []
    depths: list[float] = []
    for _ in range(sims):
        if method == "iid":
            sample = rng.choices(data, k=steps)
        else:
            sample = []
            while len(sample) < steps:
                start = rng.randrange(n)
                sample.extend(data[(start + k) % n] for k in range(length))
            del sample[steps:]
        level = 1.0
        peak = 1.0
        depth = 0.0
        hit_bust = hit_goal = None
        for t, r in enumerate(sample):
            level = level * (1.0 + r) if compound else level + r
            peak = max(peak, level)
            if peak > 0.0:
                depth = min(depth, level / peak - 1.0)
            if hit_bust is None and bust is not None and level - 1.0 <= bust:
                hit_bust = t
            if hit_goal is None and goal is not None and level - 1.0 >= goal:
                hit_goal = t
        busts += hit_bust is not None
        goals += hit_goal is not None
        bust_first += hit_bust is not None and (hit_goal is None or hit_bust <= hit_goal)
        goal_first += hit_goal is not None and (hit_bust is None or hit_goal < hit_bust)
        finals.append(level - 1.0)
        depths.append(depth)
        cagrs.append(level ** (periods_per_year / steps) - 1.0 if level > 0.0 else -1.0)
        sharpe = sharpe_ratio(sample, periods_per_year)
        if sharpe is not None:
            sharpes.append(sharpe)
    return {
        "sims": sims,
        "horizon": steps,
        "method": method,
        "bust_probability": None if bust is None else busts / sims,
        "goal_probability": None if goal is None else goals / sims,
        "bust_first_probability": None if bust is None else bust_first / sims,
        "goal_first_probability": None if goal is None else goal_first / sims,
        "final_return": _distribution(finals),
        "cagr": _distribution(cagrs),
        "sharpe": _distribution(sharpes),
        "max_drawdown": _distribution(depths),
    }
