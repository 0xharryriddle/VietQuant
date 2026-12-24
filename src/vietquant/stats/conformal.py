"""Adaptive conformal inference: prediction intervals and VaR with long-run coverage control.

Gibbs and Candès, "Adaptive Conformal Inference Under Distribution Shift", NeurIPS 2021.

Split conformal turns past nonconformity scores ``S_s`` into an interval
``ŷ_t ± Q̂_t(1 − α_t)``, where ``Q̂`` is the ``⌈(1 − α_t)(n + 1)⌉``-th smallest of the ``n``
scores observed so far.  Under exchangeability its miss rate is at most ``α``; under drift
it is not.  Adaptive conformal inference (ACI) updates the working level after every
realised outcome::

    α_{t+1} = α_t + γ (α − err_t),   err_t = 1{y_t ∉ Ĉ_t}

which guarantees ``|mean(err) − α| <= (max(α_1, 1 − α_1) + γ) / (γ T)`` for *any* sequence
(Gibbs and Candès, Proposition 4.1), with no model assumption.  ``γ = 0`` is plain
(rolling) split conformal.  ``α_t <= 0`` gives an infinite interval and ``α_t >= 1`` an
empty one (``lower = upper = ŷ``), as in the paper.

Causality: the interval for row ``t`` uses only scores and errors of rows whose outcome was
known ``delay`` steps earlier (``delay = h`` for an ``h``-step-ahead forecast), or, when each
row has its own release time, of rows released by then, so nothing here looks ahead.  The
guarantee is on the long-run average miss rate; it says nothing about conditional coverage or
interval width.
"""

from __future__ import annotations

import heapq
import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

from vietquant.stats._validate import finite_series, int_at_least, open_unit, same_length
from vietquant.stats.distributions import chi2_sf
from vietquant.tables import Table


@dataclass(frozen=True, slots=True)
class ConformalResult:
    """Per-row intervals and realised coverage.

    ``table``: ``t, prediction, actual, lower, upper, alpha_t, covered`` (``lower``/``upper``
    ``None`` and ``covered`` ``None`` during warm-up).  ``coverage`` is the share of scored rows
    whose outcome fell in its interval; ``target`` is ``1 − alpha``.
    """

    table: Table
    target: float
    coverage: float | None
    n_scored: int
    gamma: float
    mean_width: float | None


@dataclass(frozen=True, slots=True)
class VaRBacktest:
    """Conformal VaR series with exceedance statistics.

    ``table``: ``t, loss, var, alpha_t, exceed``.  ``exceed_rate`` against ``expected``
    (``1 − level``); ``kupiec_lr`` / ``kupiec_pvalue``: Kupiec's (1995) proportion-of-failures
    likelihood-ratio test of ``exceed_rate == expected`` (chi-square, 1 df).
    """

    table: Table
    level: float
    expected: float
    exceed_rate: float | None
    n_scored: int
    kupiec_lr: float | None
    kupiec_pvalue: float | None
    gamma: float


def _quantile(scores: Sequence[float], level: float) -> float:
    """``⌈level (n + 1)⌉``-th smallest score; ``inf`` beyond the sample, ``-inf`` at level <= 0."""
    n = len(scores)
    if level <= 0.0:
        return -math.inf
    k = math.ceil(level * (n + 1) - 1e-12)
    if k > n:
        return math.inf
    return sorted(scores)[max(k, 1) - 1]


def _check_gamma(gamma: float) -> float:
    if isinstance(gamma, bool) or not isinstance(gamma, int | float) or not 0.0 <= gamma < 1.0:
        raise ValueError(f"gamma must satisfy 0 <= gamma < 1, got {gamma!r}")
    return float(gamma)


def aci_run(
    predictions: Sequence[float],
    actuals: Sequence[float | None],
    times: Sequence[int],
    *,
    alpha: float,
    gamma: float,
    delay: int,
    window: int | None,
    warmup: int,
    one_sided: bool,
    release: Sequence[int] | None = None,
) -> tuple[list[float | None], list[float | None], list[float], list[bool | None]]:
    """The ACI engine on rows grouped by non-decreasing integer ``times`` (internal API).

    Rows sharing a time get intervals from the same state; the rows of time ``τ`` are released
    into the calibration set (scores, and one ``α`` update with their mean error) once the
    current time reaches ``τ + delay``.  With ``release`` (one time per row, for outcomes that
    are known at different lags), row ``r`` is released once the current time reaches
    ``release[r]`` instead and ``delay`` is not used; the rows of one time released together
    give one ``α`` update, in order of their time.  ``release[r] = times[r] + delay`` for every
    row gives the same result as ``delay``.  A ``None`` actual (not realised yet) still gets an
    interval but is never scored.  ``one_sided`` scores ``y − ŷ`` and returns
    ``(−inf, ŷ + q]``; otherwise ``|y − ŷ|`` and ``[ŷ − q, ŷ + q]``.
    """
    n = len(predictions)
    lower: list[float | None] = [None] * n
    upper: list[float | None] = [None] * n
    alphas: list[float] = [alpha] * n
    covered: list[bool | None] = [None] * n
    scores: deque[float] = deque(maxlen=window)
    pending: deque[tuple[int, list[int]]] = deque()
    waiting: list[tuple[int, int, int]] = []  # (release time, row time, row) with ``release``
    a_t = alpha

    def absorb(rows: Sequence[int]) -> None:
        nonlocal a_t
        errors = [covered[r] is False for r in rows if covered[r] is not None]
        for r in rows:
            y = actuals[r]
            if y is not None:
                diff = y - predictions[r]
                scores.append(diff if one_sided else abs(diff))
        if errors:
            a_t += gamma * (alpha - sum(errors) / len(errors))

    i = 0
    while i < n:
        tau = times[i]
        j = i
        while j < n and times[j] == tau:
            j += 1
        if release is None:
            while pending and pending[0][0] + delay <= tau:
                absorb(pending.popleft()[1])
        else:
            due: dict[int, list[int]] = {}
            while waiting and waiting[0][0] <= tau:
                _, origin, r = heapq.heappop(waiting)
                due.setdefault(origin, []).append(r)
            for origin in sorted(due):
                absorb(due[origin])
        ready = len(scores) >= warmup
        if a_t >= 1.0:
            q = -math.inf if one_sided else 0.0
        elif a_t <= 0.0:
            q = math.inf
        else:
            q = _quantile(list(scores), 1.0 - a_t) if ready else math.nan
        for r in range(i, j):
            alphas[r] = a_t
            if not ready:
                continue
            y, p = actuals[r], predictions[r]
            if one_sided:
                lower[r], upper[r] = -math.inf, p + q
            else:
                lower[r], upper[r] = p - q, p + q
            if y is not None:
                covered[r] = (y <= p + q) if one_sided else (p - q <= y <= p + q)
        if release is None:
            pending.append((tau, list(range(i, j))))
        else:
            for r in range(i, j):
                heapq.heappush(waiting, (release[r], tau, r))
        i = j
    return lower, upper, alphas, covered


def adaptive_conformal_intervals(
    predictions: Sequence[float],
    actuals: Sequence[float],
    *,
    alpha: float = 0.1,
    gamma: float = 0.005,
    window: int | None = None,
    warmup: int = 30,
    delay: int = 1,
) -> ConformalResult:
    """ACI intervals for a time-ordered forecast series (see the module docstring).

    ``predictions[t]`` is the forecast of ``actuals[t]``, made ``delay`` steps before it is
    realised.  ``window`` keeps only the latest scores (``None``: all of them); rows before
    ``warmup`` scores are available get no interval and are not scored.
    """
    pred = finite_series(predictions, "predictions")
    act = finite_series(actuals, "actuals")
    same_length(predictions=pred, actuals=act)
    alpha = open_unit(alpha, "alpha")
    gamma = _check_gamma(gamma)
    delay = int_at_least(delay, "delay", 1)
    warmup = int_at_least(warmup, "warmup", 1)
    if window is not None:
        window = int_at_least(window, "window", warmup)
    lower, upper, alphas, covered = aci_run(
        pred,
        act,
        list(range(len(pred))),
        alpha=alpha,
        gamma=gamma,
        delay=delay,
        window=window,
        warmup=warmup,
        one_sided=False,
    )
    scored = [c for c in covered if c is not None]
    widths = [
        u - lo
        for lo, u in zip(lower, upper, strict=True)
        if lo is not None and u is not None and math.isfinite(u - lo)
    ]
    table = Table(
        {
            "t": list(range(len(pred))),
            "prediction": pred,
            "actual": act,
            "lower": lower,
            "upper": upper,
            "alpha_t": alphas,
            "covered": covered,
        },
        name="conformal_intervals",
    )
    return ConformalResult(
        table,
        1.0 - alpha,
        sum(scored) / len(scored) if scored else None,
        len(scored),
        gamma,
        math.fsum(widths) / len(widths) if widths else None,
    )


def kupiec_test(exceptions: int, n: int, expected: float) -> tuple[float, float]:
    """Kupiec (1995) proportion-of-failures test: ``(LR, p-value)`` of ``x/n == expected``."""
    if isinstance(exceptions, bool) or not isinstance(exceptions, int) or not 0 <= exceptions <= n:
        raise ValueError("exceptions must be an integer in [0, n]")
    int_at_least(n, "n", 1)
    p = open_unit(expected, "expected")
    x = exceptions

    def loglik(prob: float) -> float:
        out = 0.0
        if x:
            out += x * math.log(prob)
        if n - x:
            out += (n - x) * math.log(1.0 - prob)
        return out

    lr = max(0.0, -2.0 * (loglik(p) - loglik(x / n))) if 0 < x < n else -2.0 * loglik(p)
    return lr, chi2_sf(lr, 1)


def adaptive_conformal_var(
    returns: Sequence[float],
    *,
    level: float = 0.99,
    gamma: float = 0.005,
    window: int | None = 250,
    warmup: int = 250,
) -> VaRBacktest:
    """One-sided ACI Value-at-Risk of the next return, with a Kupiec backtest.

    The score is the loss ``−r_s``; ``VaR_t`` is the conformal quantile of past losses at the
    adaptive level ``1 − α_t`` (``α = 1 − level``), so ``gamma = 0`` is rolling historical VaR
    with the split-conformal rank.  ``exceed`` marks ``loss_t > VaR_t``.  VaR is a positive
    loss in return units, as in :func:`vietquant.portfolio.historical_var`.
    """
    rets = finite_series(returns, "returns", minimum=2)
    if not isinstance(level, int | float) or isinstance(level, bool) or not 0.5 <= level < 1.0:
        raise ValueError("level must satisfy 0.5 <= level < 1")
    gamma = _check_gamma(gamma)
    warmup = int_at_least(warmup, "warmup", 1)
    if window is not None:
        window = int_at_least(window, "window", warmup)
    losses = [-r for r in rets]
    alpha = 1.0 - float(level)
    _, upper, alphas, covered = aci_run(
        [0.0] * len(losses),
        losses,
        list(range(len(losses))),
        alpha=alpha,
        gamma=gamma,
        delay=1,
        window=window,
        warmup=warmup,
        one_sided=True,
    )
    exceed = [None if c is None else not c for c in covered]
    scored = [e for e in exceed if e is not None]
    rate = sum(scored) / len(scored) if scored else None
    lr = pvalue = None
    if scored:
        lr, pvalue = kupiec_test(sum(scored), len(scored), alpha)
    table = Table(
        {
            "t": list(range(len(losses))),
            "loss": losses,
            "var": upper,
            "alpha_t": alphas,
            "exceed": exceed,
        },
        name="conformal_var",
    )
    return VaRBacktest(table, float(level), alpha, rate, len(scored), lr, pvalue, gamma)


__all__ = [
    "ConformalResult",
    "VaRBacktest",
    "adaptive_conformal_intervals",
    "adaptive_conformal_var",
    "kupiec_test",
]
