"""Position sizing for a fund: Kelly, drawdown control, fundamental law and capacity.

Equations (``mu`` is an *excess* mean return per unit time, ``sigma`` the volatility per the same
unit, ``r`` the risk-free rate in the same unit; all functions are pure and use only their inputs):

* Kelly (continuous, GBM): ``f* = mu / sigma^2``; growth ``g(f) = r + f mu - f^2 sigma^2 / 2``;
  a fraction ``c`` of Kelly grows at ``(c - c^2/2) mu^2/sigma^2`` over ``r``, i.e. a share
  ``c (2 - c)`` of the full-Kelly excess growth.  Multi-asset ``f* = Sigma^-1 mu``.
* Probability that wealth ever falls to a fraction ``x`` of its start under GBM with log drift
  ``m`` and volatility ``v``: ``x^(2 m / v^2)`` for ``m > 0`` (else 1); with ``r = 0`` and a Kelly
  multiple ``c`` this is ``x^(2/c - 1)`` (MacLean, Thorp and Ziemba, *The Kelly Capital Growth
  Investment Criterion*, World Scientific 2011; follows from the hitting probability of
  Brownian motion with drift).
* Grossman and Zhou, "Optimal investment strategies for controlling drawdowns", *Mathematical
  Finance* 3(3), 241-276, 1993: with the constraint ``W_t >= alpha M_t`` (``M`` the running
  maximum of wealth) the risky holding is proportional to the cushion ``W - alpha M``; for log
  utility the proportionality constant is ``mu / sigma^2``.  The floor is guaranteed only under
  continuous rebalancing and continuous paths: a one-period risky return below ``-1/multiplier``
  (a gap) breaches it.
* Fundamental law (Grinold, *J. Portfolio Management* 15(3), 30-37, 1989): ``IR = IC sqrt(BR)``;
  with a transfer coefficient (Clarke, de Silva and Thorley, *FAJ* 58(5), 48-66, 2002)
  ``IR = TC IC sqrt(BR)``.  Here ``TC = alpha'w / (sqrt(w'Sigma w) sqrt(alpha' Sigma^-1 alpha))``,
  the ratio of the realised to the unconstrained-optimal information ratio.
* Capacity: net profit per trade ``Q (a - k sqrt(Q))`` with ``k = Y sigma / sqrt(V)`` (square-root
  impact, Torre 1997; Toth et al. 2011) is maximal at ``Q* = (2a / (3k))^2`` where the impact cost
  is ``2a/3`` and the net profit is ``Q* a / 3``.
* Evidence-aware Kelly (:func:`kelly_fraction_from_evidence`): the edge is the Sharpe ratio
  ``SR = mu / sigma`` *estimated* on ``n`` observations and, usually, picked as the best of ``N``
  trials, so it is biased upwards.  Pure sampling error in ``mu`` does not by itself lower the
  growth-optimal ``f`` (expected log growth is linear in ``mu``); the shrinkage comes from the
  selection: ``SR`` is cut by the expected maximum Sharpe of ``N`` unskilled trials (the
  benchmark of the Deflated Sharpe Ratio, Bailey and Lopez de Prado, *J. Portfolio Management*
  40(5), 94-107, 2014) or by the multiple-testing haircut of Harvey and Liu (*J. Portfolio
  Management* 42(1), 13-28, 2015), the Kelly leverage ``f* = SR_adj / sigma`` is scaled by a
  fraction ``c`` (Thorp argues for a fraction; Benter's rule: at most one half) and ``c`` is
  capped so that the probability of
  ever losing a share ``1 - x`` of wealth is at most ``p`` (``x^(2/c - 1) <= p``).  The cap is
  exact for the continuous GBM with known drift equal to the adjusted edge: a model, not a
  guarantee.
* Drawdown cushion (:func:`gz_cushion_scale`): ``(W - alpha M)^+ / ((1 - alpha) M)``, the Grossman-
  Zhou cushion over its largest value, 1 at the running maximum and 0 at the floor ``alpha M``;
  it scales a base leverage (:class:`DrawdownCushion`).  With ``normalise=False`` the scale is
  ``(W - alpha M)^+ / W`` and ``(mu / sigma^2)`` times it is the exact Grossman-Zhou risky share.

Causality: :func:`kelly_fraction_series` uses data through ``t`` for element ``t``.  Everything
else is a function of the arguments only (the :class:`DrawdownCushion` sizer keeps the highest
equity it has seen).  Estimated means are noisy: shrink them and use a fraction of Kelly.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal

from vietquant.analytics import (
    deflated_sharpe_ratio,
    expected_max_sharpe,
    haircut_sharpe,
    sharpe_ratio,
    skewness,
)
from vietquant.analytics import kurtosis as sample_kurtosis
from vietquant.backtest.sizers import Sizer, sizer_from_spec
from vietquant.backtest.strategy import Context
from vietquant.numerics.linalg import LinAlgError, check_covariance, dot, quad_form, solve
from vietquant.optimal.impact import sqrt_impact

__all__ = [
    "CapacityEstimate",
    "DrawdownCushion",
    "EvidenceKelly",
    "KellyEvidence",
    "capacity_estimate",
    "fundamental_law_ir",
    "gz_cushion_scale",
    "gz_floor",
    "gz_risky_allocation",
    "kelly_drawdown_probability",
    "kelly_fraction",
    "kelly_fraction_for_drawdown_probability",
    "kelly_fraction_from_evidence",
    "kelly_fraction_from_returns",
    "kelly_fraction_series",
    "kelly_growth_rate",
    "kelly_growth_ratio",
    "kelly_multi",
    "kelly_multi_growth",
    "required_breadth",
    "required_ic",
    "transfer_coefficient",
    "wealth_drawdown_probability",
]


def _finite(name: str, v: float) -> float:
    if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v):
        raise ValueError(f"{name} must be a finite number")
    return float(v)


def _positive(name: str, v: float) -> float:
    v = _finite(name, v)
    if v <= 0.0:
        raise ValueError(f"{name} must be positive")
    return v


def _nonneg(name: str, v: float) -> float:
    v = _finite(name, v)
    if v < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return v


# ----------------------------------------------------------------------------------------
# Kelly
# ----------------------------------------------------------------------------------------


def kelly_fraction(excess_mean: float, sigma: float, *, fraction: float = 1.0) -> float:
    """Continuous Kelly leverage ``fraction * mu / sigma^2`` (units: multiples of wealth).

    ``excess_mean`` and ``sigma`` are per the same period (annual or daily, consistently);
    ``fraction`` in ``(0, 1]`` is the Kelly multiple ``c`` (0.5 = half Kelly).  Negative excess
    mean gives a negative (short) leverage.
    """
    mu = _finite("excess_mean", excess_mean)
    s = _positive("sigma", sigma)
    c = _positive("fraction", fraction)
    if c > 1.0:
        raise ValueError("fraction must be in (0, 1]")
    return c * mu / (s * s)


def kelly_growth_rate(leverage: float, excess_mean: float, sigma: float, rf: float = 0.0) -> float:
    """Expected log growth rate ``r + f mu - f^2 sigma^2 / 2`` per period of the GBM strategy."""
    f = _finite("leverage", leverage)
    mu = _finite("excess_mean", excess_mean)
    s = _positive("sigma", sigma)
    return _finite("rf", rf) + f * mu - 0.5 * f * f * s * s


def kelly_growth_ratio(fraction: float) -> float:
    """Share of full-Kelly excess growth earned at Kelly multiple ``c``: ``c (2 - c)``.

    Valid for ``0 <= c <= 2``; ``c = 0.5`` gives 0.75, ``c = 2`` gives 0 (zero growth).
    """
    c = _finite("fraction", fraction)
    if not 0.0 <= c <= 2.0:
        raise ValueError("fraction must be in [0, 2]")
    return c * (2.0 - c)


def kelly_multi(
    excess_means: Sequence[float],
    cov: Sequence[Sequence[float]],
    *,
    fraction: float = 1.0,
    gross_cap: float | None = None,
) -> list[float]:
    """Multi-asset continuous Kelly ``f = fraction * Sigma^-1 mu`` (multiples of wealth).

    ``cov`` must be positive definite per period matching ``excess_means``.  If ``gross_cap`` is
    given and ``sum |f_i|`` exceeds it, the vector is scaled down proportionally (this is no
    longer the Kelly optimum; it is a leverage-capped fractional Kelly).
    """
    n = check_covariance(cov)
    mu = [_finite("excess_means", v) for v in excess_means]
    if len(mu) != n:
        raise ValueError(f"excess_means must have {n} entries to match cov")
    c = _positive("fraction", fraction)
    if c > 1.0:
        raise ValueError("fraction must be in (0, 1]")
    try:
        f = solve(cov, mu)
    except LinAlgError:
        raise ValueError("cov is singular: Kelly weights are undefined") from None
    f = [c * v for v in f]
    if gross_cap is not None:
        cap = _positive("gross_cap", gross_cap)
        gross = math.fsum(abs(v) for v in f)
        if gross > cap:
            f = [v * cap / gross for v in f]
    return f


def kelly_multi_growth(
    weights: Sequence[float],
    excess_means: Sequence[float],
    cov: Sequence[Sequence[float]],
    rf: float = 0.0,
) -> float:
    """Expected log growth ``r + f'mu - f'Sigma f / 2`` of a continuously rebalanced book."""
    n = check_covariance(cov)
    f = [_finite("weights", v) for v in weights]
    mu = [_finite("excess_means", v) for v in excess_means]
    if len(f) != n or len(mu) != n:
        raise ValueError(f"weights and excess_means must have {n} entries to match cov")
    return _finite("rf", rf) + dot(f, mu) - 0.5 * quad_form(cov, f)


def wealth_drawdown_probability(
    x: float, leverage: float, excess_mean: float, sigma: float, rf: float = 0.0
) -> float:
    """P(wealth ever touches ``x * W0``), GBM with leverage ``f`` on a risky asset.

    Log drift ``m = r + f mu - f^2 sigma^2 / 2``, volatility ``v = |f| sigma``:
    ``P = x^(2 m / v^2)`` if ``m > 0`` else 1.  ``x`` in ``(0, 1)``; infinite horizon,
    continuous monitoring (an upper bound for discretely monitored paths).
    """
    x = _finite("x", x)
    if not 0.0 < x < 1.0:
        raise ValueError("x must be in (0, 1)")
    f = _finite("leverage", leverage)
    s = _positive("sigma", sigma)
    m = kelly_growth_rate(f, excess_mean, s, rf)
    if f == 0.0:
        return 0.0 if m >= 0 else 1.0
    if m <= 0.0:
        return 1.0
    return x ** (2.0 * m / (f * f * s * s))


def kelly_drawdown_probability(x: float, kelly_multiple: float) -> float:
    """``x^(2/c - 1)``: P(wealth ever falls to ``x`` of start) at Kelly multiple ``c``, ``r = 0``.

    Full Kelly (``c = 1``) gives ``x``; half Kelly gives ``x^3``; ``c >= 2`` gives 1.
    """
    x = _finite("x", x)
    if not 0.0 < x < 1.0:
        raise ValueError("x must be in (0, 1)")
    c = _positive("kelly_multiple", kelly_multiple)
    if c >= 2.0:
        return 1.0
    return x ** (2.0 / c - 1.0)


def kelly_fraction_for_drawdown_probability(x: float, probability: float) -> float:
    """Kelly multiple ``c`` with ``x^(2/c - 1) = p``: ``c = 2 / (1 + ln p / ln x)``.

    Inverse of :func:`kelly_drawdown_probability`; ``probability`` in ``(0, 1)``.  Results above
    1 mean even full Kelly meets the target (``p >= x``); they are returned unclipped.
    """
    x = _finite("x", x)
    p = _finite("probability", probability)
    if not (0.0 < x < 1.0 and 0.0 < p < 1.0):
        raise ValueError("x and probability must be in (0, 1)")
    return 2.0 / (1.0 + math.log(p) / math.log(x))


def kelly_fraction_series(
    returns: Sequence[float],
    window: int,
    *,
    rf_per_period: float = 0.0,
    fraction: float = 0.5,
    max_leverage: float | None = None,
) -> list[float | None]:
    """Rolling fractional Kelly leverage from a trailing window of simple returns.

    Element ``t`` uses ``returns[t-window+1 : t+1]`` only (causal; ``None`` until ``window``
    observations exist).  ``mu`` is the window mean return minus ``rf_per_period``, ``sigma^2``
    the unbiased window variance, ``f = fraction * mu / sigma^2`` (per-period units cancel),
    clipped to ``[-max_leverage, max_leverage]`` if given.  A zero-variance window gives 0.
    """
    if not isinstance(window, int) or window < 3:
        raise ValueError("window must be an integer >= 3")
    c = _positive("fraction", fraction)
    rf = _finite("rf_per_period", rf_per_period)
    cap = None if max_leverage is None else _positive("max_leverage", max_leverage)
    r = [_finite("returns", v) for v in returns]
    out: list[float | None] = []
    for t in range(len(r)):
        if t + 1 < window:
            out.append(None)
            continue
        w = r[t + 1 - window : t + 1]
        mean = math.fsum(w) / window
        var = math.fsum((v - mean) ** 2 for v in w) / (window - 1)
        f = 0.0 if var <= 0.0 else c * (mean - rf) / var
        if cap is not None:
            f = max(-cap, min(cap, f))
        out.append(f)
    return out


# ----------------------------------------------------------------------------------------
# Grossman-Zhou drawdown control
# ----------------------------------------------------------------------------------------


def gz_floor(running_max: float, alpha: float) -> float:
    """Wealth floor ``alpha * M`` (``alpha`` in ``[0, 1)``)."""
    m = _positive("running_max", running_max)
    a = _finite("alpha", alpha)
    if not 0.0 <= a < 1.0:
        raise ValueError("alpha must be in [0, 1)")
    return a * m


def gz_risky_allocation(
    wealth: float,
    running_max: float,
    alpha: float,
    excess_mean: float,
    sigma: float,
    *,
    multiplier_scale: float = 1.0,
    max_leverage: float | None = None,
) -> float:
    """Risky dollars ``k (W - alpha M)^+`` with ``k = multiplier_scale * mu / sigma^2``.

    ``multiplier_scale = 1`` is the log-utility rule (Grossman and Zhou 1993).  Pass a fraction
    to size more conservatively.  Zero when ``W <= alpha M`` (floor reached).  ``max_leverage``
    caps the dollars at ``max_leverage * W``; the cap weakens the floor guarantee only if it
    binds.  ``wealth`` must not exceed ``running_max`` (by definition ``M >= W``).
    """
    w = _nonneg("wealth", wealth)
    m = _positive("running_max", running_max)
    if w > m * (1.0 + 1e-12):
        raise ValueError("wealth must not exceed running_max")
    floor = gz_floor(m, alpha)
    k = _nonneg("multiplier_scale", multiplier_scale) * _finite("excess_mean", excess_mean)
    k /= _positive("sigma", sigma) ** 2
    dollars = k * max(0.0, w - floor)
    if max_leverage is not None:
        dollars = min(dollars, _positive("max_leverage", max_leverage) * w)
    return dollars


# ----------------------------------------------------------------------------------------
# Fundamental law
# ----------------------------------------------------------------------------------------


def fundamental_law_ir(ic: float, breadth: float, transfer_coefficient: float = 1.0) -> float:
    """``IR = TC * IC * sqrt(BR)``: ``ic`` the forecast/return correlation, ``breadth`` the number
    of independent bets per year (IR is then annual); ``transfer_coefficient`` in ``[0, 1]``."""
    ic_ = _finite("ic", ic)
    br = _nonneg("breadth", breadth)
    tc = _finite("transfer_coefficient", transfer_coefficient)
    if not 0.0 <= tc <= 1.0:
        raise ValueError("transfer_coefficient must be in [0, 1]")
    return tc * ic_ * math.sqrt(br)


def required_breadth(ir: float, ic: float, transfer_coefficient: float = 1.0) -> float:
    """Independent bets needed for a target IR: ``(IR / (TC IC))^2``."""
    ir_ = _finite("ir", ir)
    ic_ = _positive("ic", ic)
    tc = _positive("transfer_coefficient", transfer_coefficient)
    return (ir_ / (tc * ic_)) ** 2


def required_ic(ir: float, breadth: float, transfer_coefficient: float = 1.0) -> float:
    """Skill needed for a target IR: ``IR / (TC sqrt(BR))``."""
    ir_ = _finite("ir", ir)
    br = _positive("breadth", breadth)
    tc = _positive("transfer_coefficient", transfer_coefficient)
    return ir_ / (tc * math.sqrt(br))


def transfer_coefficient(
    alpha: Sequence[float], weights: Sequence[float], cov: Sequence[Sequence[float]]
) -> float:
    """``alpha'w / (sqrt(w'Sigma w) sqrt(alpha'Sigma^-1 alpha))``: realised over optimal IR.

    Equals 1 for ``w`` proportional to ``Sigma^-1 alpha`` and falls with constraints.  May be
    negative (a book that bets against the forecasts).  ``cov`` must be positive definite.
    """
    n = check_covariance(cov)
    a = [_finite("alpha", v) for v in alpha]
    w = [_finite("weights", v) for v in weights]
    if len(a) != n or len(w) != n:
        raise ValueError(f"alpha and weights must have {n} entries to match cov")
    try:
        x = solve(cov, a)
    except LinAlgError:
        raise ValueError("cov is singular") from None
    ir_max_sq = dot(a, x)
    var_w = quad_form(cov, w)
    if ir_max_sq <= 0.0:
        raise ValueError("alpha must be nonzero")
    if var_w <= 0.0:
        raise ValueError("weights must have positive variance")
    return dot(a, w) / math.sqrt(var_w * ir_max_sq)


# ----------------------------------------------------------------------------------------
# Capacity
# ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CapacityEstimate:
    """Optimal trade size under square-root impact.

    ``q_star`` is in the currency/units of ``adv`` (trade value if ``adv`` is a value);
    ``impact_cost`` is the fractional impact at ``q_star`` (equals ``2 alpha / 3``);
    ``net_profit`` is ``q_star * alpha / 3`` per trade; ``net_alpha`` the net edge per unit.
    """

    q_star: float
    k: float
    impact_cost: float
    net_alpha: float
    net_profit: float


def capacity_estimate(alpha: float, sigma: float, adv: float, y: float = 1.0) -> CapacityEstimate:
    """``Q* = (2a / (3k))^2`` with ``k = Y sigma / sqrt(V)`` maximising ``Q (a - k sqrt(Q))``.

    ``alpha`` is the gross edge per trade as a fraction, ``sigma`` the daily volatility fraction,
    ``adv`` the average daily volume (value, same units as the answer), ``y`` the impact
    constant (about 1).  This is per-trade capacity for one instrument; scale by the number of
    independent instruments and the trading frequency for a strategy-level figure.
    """
    a = _positive("alpha", alpha)
    s = _positive("sigma", sigma)
    v = _positive("adv", adv)
    yy = _positive("y", y)
    k = yy * s / math.sqrt(v)
    q = (2.0 * a / (3.0 * k)) ** 2
    cost = sqrt_impact(q, v, s, yy)
    return CapacityEstimate(q, k, cost, a - cost, q * (a - cost))


# ----------------------------------------------------------------------------------------
# Evidence-aware Kelly
# ----------------------------------------------------------------------------------------

SHRINK_METHODS = ("none", "deflated", "bonferroni", "holm", "bhy")


@dataclass(frozen=True, slots=True)
class KellyEvidence:
    """Result of :func:`kelly_fraction_from_evidence`.

    ``sharpe`` is the estimate, ``adjusted_sharpe`` the one the leverage is built on (same sign,
    never larger in magnitude), ``shrinkage = adjusted / sharpe`` (``None`` for a zero estimate),
    ``dsr`` the Deflated Sharpe Ratio probability when it can be computed.  ``full_kelly`` is the
    naive ``sharpe / sigma``, ``adjusted_kelly`` the same on the adjusted edge.  ``fraction`` is
    the Kelly multiple actually used (``min`` of the requested one and ``drawdown_cap``),
    ``leverage = fraction * adjusted_kelly`` (clipped to ``max_leverage``) and ``binding`` says
    what set it: ``"fraction"``, ``"drawdown"`` or ``"max_leverage"``.
    """

    sharpe: float
    adjusted_sharpe: float
    shrinkage: float | None
    method: str
    dsr: float | None
    sigma: float
    full_kelly: float
    adjusted_kelly: float
    fraction: float
    drawdown_cap: float | None
    leverage: float
    binding: str


def kelly_fraction_from_evidence(
    sharpe: float,
    n_obs: int,
    sigma: float,
    *,
    n_trials: int = 1,
    shrink: str = "deflated",
    sr_variance: float | None = None,
    rank: int = 1,
    skew: float = 0.0,
    kurtosis: float = 3.0,
    fraction: float = 0.5,
    drawdown_x: float | None = None,
    drawdown_probability: float | None = None,
    max_leverage: float | None = None,
) -> KellyEvidence:
    """Fractional Kelly leverage on a Sharpe ratio shrunk for estimation and selection.

    ``sharpe`` is the estimated Sharpe ratio per period (not annualised: ``mean / std`` of the
    excess returns), ``n_obs`` the number of return observations behind it and ``sigma`` the
    standard deviation of the strategy's period returns at unit leverage, so the full-Kelly
    leverage is ``sharpe / sigma`` (= ``mu / sigma^2``).

    ``shrink`` cuts the edge for the search that found it, using ``n_trials`` (the number of
    strategies tried, from a :class:`~vietquant.research.study.Study` or your own count):

    * ``"deflated"``: subtract the expected maximum Sharpe of ``n_trials`` unskilled trials
      (:func:`vietquant.analytics.expected_max_sharpe`, the benchmark of the Deflated Sharpe
      Ratio), floored at zero; needs ``sr_variance``, the variance of the per-period Sharpe
      across the trials, when ``n_trials > 1``;
    * ``"bonferroni"``, ``"holm"``, ``"bhy"``: the Harvey-Liu haircut
      (:func:`vietquant.analytics.haircut_sharpe`) of the strategy ranked ``rank`` among
      ``n_trials`` by p-value, which assumes normal returns;
    * ``"none"``: no shrinkage (the naive Kelly).

    A negative edge is shrunk in magnitude and keeps its sign (a short edge picked from many is as
    exaggerated as a long one).  ``fraction`` in ``(0, 1]`` is the Kelly multiple.  Giving both
    ``drawdown_x`` and ``drawdown_probability`` caps the multiple at ``c`` with
    ``x^(2/c - 1) = drawdown_probability`` (:func:`kelly_fraction_for_drawdown_probability`):
    the chance of wealth ever touching ``x`` of its start stays at or below the target if the
    adjusted edge is the true one.  ``max_leverage`` clips ``|leverage|``.  ``skew`` and
    ``kurtosis`` (not excess) only enter the reported ``dsr``.
    """
    sr = _finite("sharpe", sharpe)
    if isinstance(n_obs, bool) or not isinstance(n_obs, int) or n_obs < 2:
        raise ValueError("n_obs must be an integer >= 2")
    sig = _positive("sigma", sigma)
    if isinstance(n_trials, bool) or not isinstance(n_trials, int) or n_trials < 1:
        raise ValueError("n_trials must be a positive integer")
    if shrink not in SHRINK_METHODS:
        raise ValueError(f"shrink must be one of {', '.join(SHRINK_METHODS)}")
    c = _positive("fraction", fraction)
    if c > 1.0:
        raise ValueError("fraction must be in (0, 1]")
    if (drawdown_x is None) != (drawdown_probability is None):
        raise ValueError("give drawdown_x and drawdown_probability together")
    magnitude = abs(sr)
    sign = -1.0 if sr < 0 else 1.0
    if sr_variance is not None:
        sr_variance = _nonneg("sr_variance", sr_variance)
    if shrink == "none":
        adjusted = magnitude
    elif shrink == "deflated":
        if n_trials > 1 and sr_variance is None:
            raise ValueError("shrink='deflated' with n_trials > 1 needs sr_variance")
        adjusted = max(0.0, magnitude - expected_max_sharpe(n_trials, sr_variance or 0.0))
    else:
        haircut = haircut_sharpe(magnitude, n_obs, n_trials, method=shrink, rank=rank)
        adjusted = float(haircut["adjusted_sharpe"] or 0.0)  # type: ignore[arg-type]
    dsr = None
    if n_trials == 1 or sr_variance is not None:
        dsr = deflated_sharpe_ratio(sr, n_obs, skew, kurtosis, n_trials, sr_variance or 0.0)
    cap = None
    if drawdown_x is not None and drawdown_probability is not None:
        cap = kelly_fraction_for_drawdown_probability(drawdown_x, drawdown_probability)
    used, binding = c, "fraction"
    if cap is not None and cap < c:
        used, binding = cap, "drawdown"
    adjusted_kelly = sign * adjusted / sig
    leverage = used * adjusted_kelly
    if max_leverage is not None:
        limit = _positive("max_leverage", max_leverage)
        if abs(leverage) > limit:
            leverage, binding = math.copysign(limit, leverage), "max_leverage"
    return KellyEvidence(
        sharpe=sr,
        adjusted_sharpe=sign * adjusted,
        shrinkage=None if magnitude == 0.0 else adjusted / magnitude,
        method=shrink,
        dsr=dsr,
        sigma=sig,
        full_kelly=sr / sig,
        adjusted_kelly=adjusted_kelly,
        fraction=used,
        drawdown_cap=cap,
        leverage=leverage,
        binding=binding,
    )


def _return_moments(returns: Sequence[float]) -> tuple[float, int, float, float, float]:
    """``(sharpe, n_obs, sigma, skew, kurtosis)`` of period excess returns (sample std)."""
    r = [_finite("returns", v) for v in returns]
    n = len(r)
    if n < 4:
        raise ValueError("need at least 4 return observations")
    sharpe = sharpe_ratio(r, 1)
    if sharpe is None:
        raise ValueError("the returns have zero variance")
    mean = math.fsum(r) / n
    sd = math.sqrt(math.fsum((v - mean) ** 2 for v in r) / (n - 1))
    skew, kurt = skewness(r), sample_kurtosis(r)
    if skew is None or kurt is None:
        raise ValueError("returns are too short or constant for skewness and kurtosis")
    return sharpe, n, sd, skew, kurt


def kelly_fraction_from_returns(returns: Sequence[float], **options: object) -> KellyEvidence:
    """:func:`kelly_fraction_from_evidence` on the period *excess* returns of a strategy at unit
    leverage: ``sharpe`` is ``mean / std``, ``n_obs`` their count, ``sigma`` the sample standard
    deviation, ``skew`` and ``kurtosis`` the sample ones; ``options`` are the keyword arguments of
    that function (``n_trials``, ``shrink``, ``sr_variance``, ``fraction``, ...).  In-sample: the
    returns that produced the edge also size it, which is what the shrinkage is for."""
    sharpe, n, sigma, skew, kurt = _return_moments(returns)
    return kelly_fraction_from_evidence(
        sharpe,
        n,
        sigma,
        skew=options.pop("skew", skew),  # type: ignore[arg-type]
        kurtosis=options.pop("kurtosis", kurt),  # type: ignore[arg-type]
        **options,  # type: ignore[arg-type]
    )


class EvidenceKelly(Sizer):
    """Engine sizer: commit ``leverage`` of equity, the evidence-aware fractional Kelly of
    :func:`kelly_fraction_from_evidence` (slot ``sizers``, name ``evidence_kelly``).

    Parameters are those of the function (``sharpe``, ``n_obs``, ``sigma`` and the keywords;
    ``fraction`` defaults to 0.5, ``max_leverage`` to 1: at most the whole equity); the
    leverage is computed once.  The sizer is unsigned: a non-positive adjusted edge sizes to 0
    (give the Sharpe of the short side and ``direction="short"`` to short).  :meth:`from_returns`
    builds one from a return series.  ``max_fraction`` caps the notional as for every sizer.
    """

    name = "evidence_kelly"

    def __init__(
        self,
        sharpe: float,
        n_obs: int,
        sigma: float,
        *,
        n_trials: int = 1,
        shrink: str = "deflated",
        sr_variance: float | None = None,
        rank: int = 1,
        skew: float = 0.0,
        kurtosis: float = 3.0,
        fraction: float = 0.5,
        drawdown_x: float | None = None,
        drawdown_probability: float | None = None,
        max_leverage: float | None = 1.0,
        max_fraction: float | None = None,
    ) -> None:
        self.evidence = kelly_fraction_from_evidence(
            sharpe,
            n_obs,
            sigma,
            n_trials=n_trials,
            shrink=shrink,
            sr_variance=sr_variance,
            rank=rank,
            skew=skew,
            kurtosis=kurtosis,
            fraction=fraction,
            drawdown_x=drawdown_x,
            drawdown_probability=drawdown_probability,
            max_leverage=max_leverage,
        )
        if max_fraction is not None:
            _positive("max_fraction", max_fraction)
        self.max_fraction = max_fraction

    @classmethod
    def from_returns(
        cls, returns: Sequence[float], *, max_fraction: float | None = None, **options: object
    ) -> EvidenceKelly:
        """A sizer from the period excess returns of the strategy (see
        :func:`kelly_fraction_from_returns`; ``options`` are the constructor's keywords)."""
        sharpe, n, sigma, skew, kurt = _return_moments(returns)
        options.setdefault("skew", skew)
        options.setdefault("kurtosis", kurt)
        return cls(sharpe, n, sigma, max_fraction=max_fraction, **options)  # type: ignore[arg-type]

    @property
    def leverage(self) -> float:
        """Fraction of equity committed (0 for a non-positive adjusted edge)."""
        return max(0.0, self.evidence.leverage)

    def notional(self, ctx: Context, symbol: str, price: Decimal, stop: Decimal | None) -> Decimal:
        return ctx.portfolio.equity * Decimal(str(self.leverage))


# ----------------------------------------------------------------------------------------
# Grossman-Zhou drawdown cushion
# ----------------------------------------------------------------------------------------


def gz_cushion_scale(
    wealth: float, running_max: float, alpha: float, *, normalise: bool = True
) -> float:
    """Grossman-Zhou cushion as a position scale.

    ``normalise=True``: ``(W - alpha M)^+ / ((1 - alpha) M)``, the cushion over the floor
    ``alpha M`` relative to its largest value (reached at ``W = M``): 1 at the running maximum,
    falling linearly to 0 at the floor, 0 below it.  ``normalise=False``: ``(W - alpha M)^+ / W``,
    the share of the unconstrained risky holding ``f W`` that Grossman and Zhou allow, so that
    ``(mu / sigma^2) * W * scale`` is their risky amount ``k (W - alpha M)``
    (:func:`gz_risky_allocation`).  ``alpha`` in ``[0, 1)``; ``wealth`` must not exceed
    ``running_max``.
    """
    w = _nonneg("wealth", wealth)
    m = _positive("running_max", running_max)
    if w > m * (1.0 + 1e-12):
        raise ValueError("wealth must not exceed running_max")
    cushion = max(0.0, w - gz_floor(m, alpha))
    if normalise:
        return min(1.0, cushion / ((1.0 - alpha) * m))
    return cushion / w if w > 0.0 else 0.0


class DrawdownCushion(Sizer):
    """Scale another sizer by the Grossman-Zhou cushion (slot ``sizers``, name
    ``drawdown_cushion``): ``inner`` (a sizer, a name or a ``{"name": ..., **params}`` spec) sets
    the size and :func:`gz_cushion_scale` shrinks it as equity falls from its running maximum
    towards the floor ``alpha`` times that maximum, where no new position is sized.

    The sizer is **stateful**: the running maximum is the highest equity it has seen (``peak`` at
    the start, if given), updated at every sizing call and by :meth:`observe`.  Call
    :meth:`observe` on every bar to track the true maximum (a strategy that only sizes at entries
    sees only the equity at those moments, so its maximum, and the cushion, lag); build a new
    instance per backtest or call :meth:`reset`.  The continuous-time guarantee of the floor
    does not hold for gaps or for sizes that are only set at entries.  ``max_fraction`` caps the
    notional of the scaled size.
    """

    name = "drawdown_cushion"

    def __init__(
        self,
        inner: Sizer | str | Mapping[str, object],
        alpha: float = 0.8,
        *,
        peak: float | Decimal | None = None,
        max_fraction: float | None = None,
    ) -> None:
        a = _finite("alpha", alpha)
        if not 0.0 <= a < 1.0:
            raise ValueError("alpha must be in [0, 1)")
        self.inner = sizer_from_spec(inner)  # type: ignore[arg-type]
        self.alpha = a
        self._start = None if peak is None else Decimal(str(_positive("peak", float(peak))))
        self.peak: Decimal | None = self._start
        if max_fraction is not None:
            _positive("max_fraction", max_fraction)
        self.max_fraction = max_fraction

    def reset(self) -> None:
        """Forget the running maximum (back to ``peak``)."""
        self.peak = self._start

    def observe(self, ctx: Context) -> Decimal:
        """Update the running maximum with the current equity and return it."""
        equity = ctx.portfolio.equity
        self.peak = equity if self.peak is None else max(self.peak, equity)
        return self.peak

    def scale(self, ctx: Context) -> float:
        """The cushion scale at the current equity (updates the running maximum)."""
        peak = self.observe(ctx)
        equity = ctx.portfolio.equity
        if peak <= 0 or equity <= 0:
            return 0.0
        return gz_cushion_scale(float(equity), float(peak), self.alpha)

    def notional(self, ctx: Context, symbol: str, price: Decimal, stop: Decimal | None) -> Decimal:
        factor = Decimal(str(self.scale(ctx)))
        cash = self.inner.notional(ctx, symbol, price, stop)
        if self.inner.max_fraction is not None:
            cash = min(cash, ctx.portfolio.equity * Decimal(str(self.inner.max_fraction)))
        return cash * factor
