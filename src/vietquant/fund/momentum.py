"""Momentum upgrades and multi-factor blends on return panels (stdlib only, causal).

Every function maps a *panel* ``dict[str, list[float | None]]`` of simple periodic returns
(shared timeline, ``None`` = no observation) to per-date outputs, with the conventions of
:mod:`vietquant.fund.signals`: element ``t`` uses data through index ``t`` only and weights
decided at ``t`` earn the return of ``t + 1``.  A date on which a signal is not yet defined
gives ``{}`` (flat) or ``None``; nothing is filled in.

* :func:`dynamic_momentum_scale`, :func:`dynamic_momentum_weights`: Daniel & Moskowitz (2016),
  "Momentum crashes", J. Financial Economics 122(2): 221-247.  The weight on the winner-minus-loser
  portfolio (WML) is ``w* = mu / sigma^2 / (2 lambda)`` (their Eq. 6), where ``mu`` is the
  conditional mean forecast by the regression of WML on the bear-market indicator times the market
  variance (their Eq. 4, column 4 of Table 5; the out-of-sample version, Eq. 9, refits it on an
  expanding window) and ``sigma^2`` is the variance of the daily WML returns over the preceding
  126 days (their Table 7, "dyn, out-of-sample").  The paper fits a GJR-GARCH(1,1) to WML for its
  in-sample variant; that variant is not implemented here.
* :func:`residual_momentum_scores`, :func:`residual_momentum_weights`: Blitz, Huij & Martens
  (2011), "Residual momentum", J. Empirical Finance 18(3): 506-521.  A rolling regression of each
  return on the factors; the score is the sum of the residuals over the formation window divided by
  their standard deviation over the same window.
* :func:`multi_factor_blend`, :func:`value_momentum_weights`: Asness, Moskowitz & Pedersen (2013),
  "Value and momentum everywhere", J. Finance 68(3): 929-985.  Rank-centred weights of each signal
  are combined (their 50/50 value-momentum factor is the default), optionally with each component
  sized by its own trailing volatility and the book scaled to a volatility target.

Whole-sample choices do not occur: the regression and the volatility calibration are expanding
or rolling, and each function has a perturbation test (changing data after ``t`` must not change
the output at ``t``).  These are textbook rules applied to the data you supply, not evidence that
they earn money on it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from vietquant.fund.signals import (
    Panel,
    Weights,
    _check_gross,
    _int_at_least,
    _panel,
    _positive,
    _rank_panel,
    _returns,
    cross_sectional_momentum,
    ewma_volatility,
    rank_weights,
    realised_variance,
    trailing_return,
    value_scores,
)
from vietquant.numerics.linalg import cho_solve, cholesky

__all__ = [
    "BLEND_SCALES",
    "DynamicMomentum",
    "dynamic_momentum_scale",
    "dynamic_momentum_weights",
    "momentum_scores",
    "multi_factor_blend",
    "residual_momentum_scores",
    "residual_momentum_weights",
    "value_momentum_weights",
]

BLEND_SCALES = ("none", "inverse_vol")


# ----------------------------------------------------------------------------- helpers


def _book_returns(returns: Panel, weights: Sequence[Mapping[str, float]]) -> list[float | None]:
    """Return of the book held from ``t - 1``: ``sum_i w_i[t-1] r_i[t]`` (``None`` returns count 0).

    ``None`` at ``t = 0`` and on dates after an empty (flat) weight set.
    """
    out: list[float | None] = [None]
    for t in range(1, len(weights)):
        w = weights[t - 1]
        if not w:
            out.append(None)
            continue
        out.append(sum(x * (returns[s][t] or 0.0) for s, x in w.items()))
    return out[: len(weights)]


def _equal_weight(returns: Panel, names: Sequence[str], n: int) -> list[float | None]:
    """Equal-weighted cross-sectional mean return per date (``None`` when nobody reports)."""
    out: list[float | None] = []
    for t in range(n):
        vals = [v for s in names if (v := returns[s][t]) is not None]
        out.append(sum(vals) / len(vals) if vals else None)
    return out


def _scaled(weights: Mapping[str, float], factor: float) -> Weights:
    return {s: w * factor for s, w in weights.items()}


def _cap_gross(weights: Weights, max_leverage: float | None) -> Weights:
    if max_leverage is None:
        return weights
    gross = sum(abs(w) for w in weights.values())
    return _scaled(weights, max_leverage / gross) if gross > max_leverage else weights


class _Welford:
    def __init__(self) -> None:
        self.n = 0
        self.mean = 0.0
        self.m2 = 0.0

    def add(self, x: float) -> None:
        self.n += 1
        d = x - self.mean
        self.mean += d / self.n
        self.m2 += d * (x - self.mean)

    def std(self) -> float:
        return math.sqrt(self.m2 / (self.n - 1)) if self.n > 1 else 0.0


def momentum_scores(
    returns: Panel, lookback: int = 252, skip: int = 21
) -> dict[str, list[float | None]]:
    """12-1 style momentum scores ``prod(1 + r) - 1`` over ``lookback - skip`` periods ending
    ``skip`` periods before ``t`` (the score behind :func:`cross_sectional_momentum`), causal."""
    _int_at_least(lookback, "lookback")
    _int_at_least(skip, "skip", 0)
    if skip >= lookback:
        raise ValueError("skip must be smaller than lookback")
    names, _ = _panel(returns)
    return {s: trailing_return(returns[s], lookback - skip, skip) for s in names}


# ----------------------------------------------------------------------------- dynamic momentum


@dataclass(frozen=True)
class DynamicMomentum:
    """Output of :func:`dynamic_momentum_scale` (one entry per date, ``None`` = not defined).

    ``scale[t]`` is the multiplier on the WML book decided at ``t`` (held over ``t + 1``);
    ``mean[t]`` and ``variance[t]`` are the per-period forecasts of the WML return and variance
    behind it; ``bear[t]`` is the bear-market indicator ``I_B``; ``market_variance[t]`` is the
    variance of the market return over the trailing window; ``returns[t] = scale[t-1] * wml[t]``
    is the dynamic book's realised return.
    """

    scale: list[float | None]
    mean: list[float | None]
    variance: list[float | None]
    bear: list[bool | None]
    market_variance: list[float | None]
    wml: list[float | None]
    returns: list[float | None]


def dynamic_momentum_scale(
    wml: Sequence[float | None],
    market: Sequence[float | None],
    *,
    bear_window: int = 504,
    variance_window: int = 126,
    wml_variance_window: int = 126,
    vol_target: float = 0.19,
    annualisation: float = 252.0,
    min_periods: int = 126,
    min_scale: float | None = None,
    max_scale: float | None = None,
) -> DynamicMomentum:
    """Dynamic momentum scale on a WML return series (Daniel & Moskowitz 2016), causal.

    With ``I_B[t] = 1`` when the market's cumulative return over the last ``bear_window``
    periods (24 months: 504 daily periods) is negative and ``s2m[t]`` the variance (ddof 1) of
    the market return over the last ``variance_window`` periods (126 days in the paper), the mean
    of the next WML return is forecast by the regression (their Eq. 4, column 4 of Table 5; Eq. 9)

        wml[s] = g0 + g_int * I_B[s-1] * s2m[s-1] + e[s]

    fitted by OLS on every pair observed through ``t`` (an expanding window, so the forecast is
    out of sample) after ``min_periods`` pairs: ``mean[t] = g0 + g_int * I_B[t] * s2m[t]``.  While
    the interaction has never been non-zero (no bear market yet) the slope is 0 and ``g0`` is the
    mean WML return, as in the paper.  The variance forecast is the variance of ``wml`` over the
    last ``wml_variance_window`` periods.  The raw weight is ``mean / variance`` (Eq. 6 with the
    scalar ``1 / (2 lambda)`` dropped) and the scale is ``c * mean / variance`` where ``c`` makes
    the dynamic book's volatility equal ``vol_target`` (annualised with ``annualisation``) over
    the observations through ``t``: the paper chooses ``lambda`` in sample, this is its causal
    expanding version.  ``vol_target=0.19`` is the volatility of the market in the paper's
    sample, not a recommendation.  The scale can be negative (the paper's weight is negative in
    82 months): ``min_scale=0`` turns it into a pure exposure cut; ``max_scale`` caps the
    leverage.  Both bound ``scale`` after calibration.

    ``wml`` and ``market`` are simple per-period returns on one timeline.  ``None`` until the
    regression has ``min_periods`` pairs and the calibration ``min_periods`` dynamic returns.
    """
    f = _returns(wml, "wml")
    m = _returns(market, "market")
    if len(f) != len(m):
        raise ValueError("wml and market must share one length")
    bear_n = _int_at_least(bear_window, "bear_window")
    _int_at_least(variance_window, "variance_window", 2)
    _int_at_least(wml_variance_window, "wml_variance_window", 2)
    goal = _positive(vol_target, "vol_target") / math.sqrt(
        _positive(annualisation, "annualisation")
    )
    need = _int_at_least(min_periods, "min_periods", 2)
    for name, bound in (("min_scale", min_scale), ("max_scale", max_scale)):
        if bound is not None and not math.isfinite(bound):
            raise ValueError(f"{name} must be finite")
    if min_scale is not None and max_scale is not None and min_scale > max_scale:
        raise ValueError("min_scale must not exceed max_scale")
    n = len(f)

    logs = [0.0]
    missing = [0]
    for v in m:
        logs.append(logs[-1] + (math.log1p(v) if v is not None else 0.0))
        missing.append(missing[-1] + (v is None))
    bear: list[bool | None] = []
    for t in range(n):
        start = t + 1 - bear_n
        bear.append(
            None if start < 0 or missing[t + 1] != missing[start] else logs[t + 1] < logs[start]
        )
    mvar = realised_variance(m, variance_window)
    fvar = realised_variance(f, wml_variance_window)
    x: list[float | None] = [
        None if b is None or v is None else (v if b else 0.0)
        for b, v in zip(bear, mvar, strict=True)
    ]

    count = sx = sy = sxx = sxy = 0.0
    mean: list[float | None] = []
    raw: list[float | None] = []
    for t in range(n):
        if t >= 1 and x[t - 1] is not None and f[t] is not None:
            xi, yi = x[t - 1], f[t]
            count += 1.0
            sx += xi  # type: ignore[operator]
            sy += yi  # type: ignore[operator]
            sxx += xi * xi  # type: ignore[operator]
            sxy += xi * yi  # type: ignore[operator]
        mu: float | None = None
        if count >= need and x[t] is not None:
            spread = sxx - sx * sx / count
            slope = (sxy - sx * sy / count) / spread if spread > 1e-12 * sxx else 0.0
            mu = (sy - slope * sx) / count + slope * x[t]  # type: ignore[operator]
        mean.append(mu)
        var = fvar[t]
        raw.append(mu / var if mu is not None and var is not None and var > 0 else None)

    dyn = _Welford()
    scale: list[float | None] = []
    returns: list[float | None] = [None]
    for t in range(n):
        if t >= 1 and raw[t - 1] is not None and f[t] is not None:
            dyn.add(raw[t - 1] * f[t])  # type: ignore[operator]
        spread = dyn.std() if dyn.n >= need else 0.0
        if raw[t] is None or not spread > 0:
            scale.append(None)
            continue
        s = goal / spread * raw[t]  # type: ignore[operator]
        if min_scale is not None:
            s = max(s, min_scale)
        if max_scale is not None:
            s = min(s, max_scale)
        scale.append(s)
    for t in range(1, n):
        prev = scale[t - 1]
        returns.append(None if prev is None or f[t] is None else prev * f[t])  # type: ignore[operator]
    return DynamicMomentum(scale, mean, fvar, bear, mvar, list(f), returns[:n])


def dynamic_momentum_weights(
    returns: Panel,
    lookback: int = 252,
    skip: int = 21,
    gross: float = 2.0,
    market: Sequence[float | None] | None = None,
    *,
    bear_window: int = 504,
    variance_window: int = 126,
    wml_variance_window: int = 126,
    vol_target: float = 0.19,
    annualisation: float = 252.0,
    min_periods: int = 126,
    min_scale: float | None = None,
    max_scale: float | None = None,
) -> list[Weights]:
    """Cross-sectional momentum weights scaled by the Daniel-Moskowitz dynamic scale, causal.

    The base book is :func:`cross_sectional_momentum` (``lookback``, ``skip``, ``gross``); its
    realised returns are the WML series; ``market`` is the market return series used for the
    bear-market indicator and the market variance (default: the equal-weighted cross-sectional
    mean of ``returns``).  The result at ``t`` is ``scale[t] * base[t]`` (see
    :func:`dynamic_momentum_scale` for the scale and its parameters); ``{}`` while the scale is
    undefined, which needs about ``max(bear_window, lookback) + 2 * min_periods`` periods of
    history.  With the guard the scale carries the leverage: the book's volatility is
    ``vol_target`` whatever ``gross`` is, which only fixes the base book that is scaled.
    """
    g = _check_gross(gross)
    names, n = _panel(returns)
    base = cross_sectional_momentum(returns, lookback, skip, g)
    if market is None:
        market = _equal_weight(returns, names, n)
    elif len(market) != n:
        raise ValueError("market must have one entry per date")
    result = dynamic_momentum_scale(
        _book_returns(returns, base),
        market,
        bear_window=bear_window,
        variance_window=variance_window,
        wml_variance_window=wml_variance_window,
        vol_target=vol_target,
        annualisation=annualisation,
        min_periods=min_periods,
        min_scale=min_scale,
        max_scale=max_scale,
    )
    return [{} if s is None else _scaled(w, s) for s, w in zip(result.scale, base, strict=True)]


# ----------------------------------------------------------------------------- residual momentum


def residual_momentum_scores(
    returns: Panel,
    factors: Panel | None = None,
    window: int = 756,
    lookback: int = 252,
    skip: int = 21,
) -> dict[str, list[float | None]]:
    """Residual momentum scores (Blitz, Huij & Martens 2011), causal.

    At ``t`` every return is regressed by OLS, with an intercept, on the ``factors`` over the last
    ``window`` periods (36 months: 756 daily periods; their Eq. 1).  The score is the sum of the
    residuals over the formation window, the ``lookback - skip`` periods ending ``skip`` periods
    before ``t`` (12-1 months, as :func:`cross_sectional_momentum`), divided by the standard
    deviation (ddof 1) of those residuals: stock-specific momentum per unit of stock-specific risk.
    ``factors`` is a panel of factor returns on the same timeline (market, SMB, HML, ... e.g. from
    :func:`vietquant.fund.factors.fama_french_factors`); ``None`` uses the equal-weighted mean
    return of ``returns`` as the one market factor.  The score is ``None`` while the regression
    window is incomplete (a ``None`` return or factor inside it) or the residuals are flat.
    Factors that are collinear or constant over a window raise ``ValueError``.

    Rolling sums make each date O(1) in ``window``.  Note that residuals have zero mean over the
    regression window, so a drift that spans the whole window is absorbed by the intercept and only
    a move concentrated in the formation window scores.
    """
    win = _int_at_least(window, "window", 3)
    _int_at_least(lookback, "lookback")
    _int_at_least(skip, "skip", 0)
    form = lookback - skip
    if form < 3:
        raise ValueError("lookback - skip must be at least 3")
    if lookback > win:
        raise ValueError("window must be at least lookback")
    names, n = _panel(returns)
    fac: dict[str, list[float | None]]
    if factors is None:
        fac = {"market": _equal_weight(returns, names, n)}
    else:
        fnames, fn = _panel(factors, "factors")
        if fn != n:
            raise ValueError("factors must share the timeline of returns")
        fac = {k: list(factors[k]) for k in fnames}
    p = len(fac) + 1
    if win <= p:
        raise ValueError("window must exceed the number of factors plus one")

    # Row s of the design is x_s = (1, f_1[s], ..., f_K[s]); prefix sums make every window O(1).
    cols = [[1.0] * n, *[[0.0 if v is None else float(v) for v in fac[k]] for k in fac]]
    fmiss = [0]
    for s in range(n):
        fmiss.append(fmiss[-1] + any(fac[k][s] is None for k in fac))
    pre_x = [_prefix(c) for c in cols]
    pre_xx = [
        [_prefix([cols[a][s] * cols[b][s] for s in range(n)]) for b in range(p)] for a in range(p)
    ]

    out: dict[str, list[float | None]] = {}
    ys = {}
    for s in names:
        col = [0.0 if v is None else float(v) for v in returns[s]]
        miss = [0]
        for v in returns[s]:
            miss.append(miss[-1] + (v is None))
        ys[s] = (
            _prefix(col),
            _prefix([v * v for v in col]),
            [_prefix([col[k] * cols[a][k] for k in range(n)]) for a in range(p)],
            miss,
        )
        out[s] = [None] * n
    for t in range(win - 1, n):
        lo = t + 1 - win
        if fmiss[t + 1] != fmiss[lo]:
            continue
        xtx = [[pre_xx[a][b][t + 1] - pre_xx[a][b][lo] for b in range(p)] for a in range(p)]
        try:
            chol = cholesky(xtx)
        except ValueError:
            raise ValueError(
                f"factor returns are collinear or constant in the window ending at index {t}"
            ) from None
        f_lo, f_hi = t - skip - form + 1, t - skip + 1  # formation window [f_lo, f_hi)
        sub_x = [pre_x[a][f_hi] - pre_x[a][f_lo] for a in range(p)]
        sub_xx = [[pre_xx[a][b][f_hi] - pre_xx[a][b][f_lo] for b in range(p)] for a in range(p)]
        for s in names:
            py, pyy, pxy, miss = ys[s]
            if miss[t + 1] != miss[lo]:
                continue
            beta = cho_solve(chol, [pxy[a][t + 1] - pxy[a][lo] for a in range(p)])
            sum_y = py[f_hi] - py[f_lo]
            sum_yy = pyy[f_hi] - pyy[f_lo]
            sum_xy = [pxy[a][f_hi] - pxy[a][f_lo] for a in range(p)]
            sum_e = sum_y - sum(beta[a] * sub_x[a] for a in range(p))
            sum_ee = (
                sum_yy
                - 2.0 * sum(beta[a] * sum_xy[a] for a in range(p))
                + sum(beta[a] * sub_xx[a][b] * beta[b] for a in range(p) for b in range(p))
            )
            var = (sum_ee - sum_e * sum_e / form) / (form - 1)
            if var > 1e-12 * sum_yy / form:
                out[s][t] = sum_e / math.sqrt(var)
    return out


def _prefix(values: Sequence[float]) -> list[float]:
    acc = [0.0]
    for v in values:
        acc.append(acc[-1] + v)
    return acc


def residual_momentum_weights(
    returns: Panel,
    factors: Panel | None = None,
    window: int = 756,
    lookback: int = 252,
    skip: int = 21,
    gross: float = 2.0,
) -> list[Weights]:
    """Rank-centred weights of :func:`residual_momentum_scores` (dollar neutral, causal)."""
    g = _check_gross(gross)
    scores = residual_momentum_scores(returns, factors, window, lookback, skip)
    n = len(next(iter(scores.values())))
    return _rank_panel(scores, n, g)


# ----------------------------------------------------------------------------- blends


def _group_weights(
    scores: Mapping[str, float | None], gross: float, groups: Mapping[str, str] | None
) -> Weights:
    if groups is None:
        return rank_weights(scores, gross)
    buckets: dict[str, dict[str, float | None]] = {}
    for s, v in scores.items():
        if v is not None:
            buckets.setdefault(groups[s], {})[s] = v
    out: Weights = {}
    for members in buckets.values():
        out.update(rank_weights(members, gross / len(buckets)))
    return out


def multi_factor_blend(
    returns: Panel,
    signals: Mapping[str, Panel],
    coefficients: Mapping[str, float] | None = None,
    gross: float = 2.0,
    scale: Literal["none", "inverse_vol"] = "none",
    vol_target: float | None = None,
    groups: Mapping[str, str] | None = None,
    center_of_mass: float = 60.0,
    annualisation: float = 252.0,
    min_periods: int = 20,
    max_leverage: float | None = None,
) -> list[Weights]:
    """Rank-weighted blend of several signals, optionally volatility scaled, causal.

    ``signals`` maps a name to a score panel (symbol to a per-date score, higher = long, ``None`` =
    unknown), for example :func:`momentum_scores`, :func:`value_scores`,
    :func:`residual_momentum_scores` or a carry panel.  Each signal becomes a rank-centred book
    ``W_k[t]`` by :func:`rank_weights` (``sum |w| = gross``; with ``groups``, symbol to class
    name, the ranking is within each class and every class present gets an equal share of the
    gross, as Asness-Moskowitz-Pedersen rank within an asset class).  The blend is

        w[t] = sum_k c_k * m_k[t] * W_k[t]

    with ``c_k`` the ``coefficients`` (default equal, ``1 / K``; AMP's value-momentum factor is
    ``(0.5, 0.5)``) and ``m_k = 1`` for ``scale="none"``.  ``scale="inverse_vol"`` sizes every
    component by its own trailing volatility so that each contributes equal risk:
    ``m_k[t] = mean_j(sigma_j[t]) / sigma_k[t]`` with ``sigma_k`` the EWMA volatility
    (:func:`ewma_volatility`) of the realised returns of book ``k``.  ``vol_target`` then scales the
    whole blend by ``vol_target / sigma_blend[t]``, the EWMA volatility of the realised returns of
    the unscaled blend, and ``max_leverage`` caps the gross exposure ``sum |w|``.

    The blend is ``{}`` until every component has a book (and every needed volatility exists), so a
    value-momentum blend is flat until the five-year value score exists rather than silently being
    momentum only.  ``returns`` fixes the timeline and prices the volatilities.
    """
    g = _check_gross(gross)
    names, n = _panel(returns)
    if not isinstance(signals, Mapping) or not signals:
        raise ValueError("signals must be a non-empty mapping of name to score panel")
    keys = list(signals)
    for k in keys:
        series = signals[k]
        if not isinstance(series, Mapping) or not series:
            raise ValueError(f"signals[{k!r}] must be a non-empty mapping of symbol to scores")
        unknown = sorted(set(series) - set(names))
        if unknown:
            raise ValueError(f"signals[{k!r}] names symbols missing from returns: {unknown}")
        if any(len(v) != n for v in series.values()):
            raise ValueError(f"signals[{k!r}] must share the timeline of returns")
    if coefficients is None:
        coef = dict.fromkeys(keys, 1.0 / len(keys))
    else:
        if set(coefficients) != set(keys):
            raise ValueError("coefficients must name exactly the signals")
        coef = {k: float(coefficients[k]) for k in keys}
        if not all(math.isfinite(c) for c in coef.values()) or not any(coef.values()):
            raise ValueError("coefficients must be finite and not all zero")
    if scale not in BLEND_SCALES:
        raise ValueError(f"scale must be one of {', '.join(BLEND_SCALES)}")
    goal = None if vol_target is None else _positive(vol_target, "vol_target")
    if max_leverage is not None:
        _positive(max_leverage, "max_leverage")
    if groups is not None:
        missing = sorted({s for k in keys for s in signals[k]} - set(groups))
        if missing:
            raise ValueError(f"groups must name every ranked symbol, missing: {missing}")

    books = {
        k: [_group_weights({s: v[t] for s, v in signals[k].items()}, g, groups) for t in range(n)]
        for k in keys
    }
    vols: dict[str, list[float | None]] = {}
    if scale == "inverse_vol":
        vols = {
            k: ewma_volatility(
                _book_returns(returns, books[k]), center_of_mass, annualisation, min_periods
            )
            for k in keys
        }
    unscaled: list[Weights] = []
    for t in range(n):
        if any(not books[k][t] for k in keys):
            unscaled.append({})
            continue
        mult = dict.fromkeys(keys, 1.0)
        if scale == "inverse_vol":
            sig = [vols[k][t] for k in keys]
            if any(v is None or not v > 0 for v in sig):
                unscaled.append({})
                continue
            ref = sum(sig) / len(sig)  # type: ignore[arg-type]
            mult = {k: ref / vols[k][t] for k in keys}  # type: ignore[operator]
        w: Weights = {}
        for k in keys:
            for s, x in books[k][t].items():
                w[s] = w.get(s, 0.0) + coef[k] * mult[k] * x
        unscaled.append(w)
    if goal is None:
        return [_cap_gross(w, max_leverage) for w in unscaled]
    realised = ewma_volatility(
        _book_returns(returns, unscaled), center_of_mass, annualisation, min_periods
    )
    out: list[Weights] = []
    for w, sigma in zip(unscaled, realised, strict=True):
        if not w or sigma is None or not sigma > 0:
            out.append({})
        else:
            out.append(_cap_gross(_scaled(w, goal / sigma), max_leverage))
    return out


def value_momentum_weights(
    returns: Panel,
    lookback: int = 252,
    skip: int = 21,
    years: float = 5.0,
    periods_per_year: int = 252,
    weights: tuple[float, float] = (0.5, 0.5),
    gross: float = 2.0,
    scale: Literal["none", "inverse_vol"] = "none",
    vol_target: float | None = None,
    groups: Mapping[str, str] | None = None,
    max_leverage: float | None = None,
) -> list[Weights]:
    """Value and momentum everywhere (Asness-Moskowitz-Pedersen 2013): the 50/50 blend, causal.

    Value is :func:`value_scores` (``years`` back, ``periods_per_year``; the non-equity 5-year
    reversal measure of the paper), momentum is :func:`momentum_scores` (``lookback``, ``skip``);
    ``weights = (value, momentum)`` are the blend coefficients.  The remaining parameters are those
    of :func:`multi_factor_blend`.  Flat until the value score exists (``years`` plus half a year of
    history).
    """
    if len(weights) != 2:
        raise ValueError("weights must be a (value, momentum) pair")
    return multi_factor_blend(
        returns,
        {
            "value": value_scores(returns, years, periods_per_year),
            "momentum": momentum_scores(returns, lookback, skip),
        },
        {"value": weights[0], "momentum": weights[1]},
        gross=gross,
        scale=scale,
        vol_target=vol_target,
        groups=groups,
        annualisation=float(periods_per_year),
        max_leverage=max_leverage,
    )
