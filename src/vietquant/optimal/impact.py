"""Market-impact estimation: square-root law, propagator model and the gamma-beta link.

**Square-root law.**  The price move caused by a metaorder of ``Q`` shares executed over one
day is ``I = Y sigma_D (Q / V_D)^delta`` with ``sigma_D`` the daily volatility, ``V_D`` the
daily volume, ``Y = O(1)`` and ``delta ~ 1/2``: Torre, *BARRA Market Impact Model Handbook*,
1997; Almgren, Thum, Hauptmann and Li, "Direct estimation of equity market impact", *Risk* 18,
2005; Toth, Lemperiere, Deremble, de Lataillade, Kockelkoren and Bouchaud, "Anomalous price
impact and the critical nature of liquidity in financial markets", *Physical Review X* 1,
021006, 2011, DOI 10.1103/PhysRevX.1.021006; Bouchaud, Bonart, Donier and Gould, *Trades, Quotes
and Prices*, CUP 2018.  :func:`fit_square_root_impact` regresses
``ln(I / sigma) = ln Y + delta ln(Q / V)`` by ordinary least squares over metaorders.

**Propagator model.**  Bouchaud, Gefen, Potters and Wyart, "Fluctuations and response in
financial markets: the subtle nature of 'random' price changes", *Quantitative Finance* 4(2),
176-190, 2004, DOI 10.1080/14697680400000022 (see also Gatheral, "No-dynamic-arbitrage and
market impact", *Quantitative Finance* 10(7), 749-759, 2010, DOI 10.1080/14697680903373692).
With trade signs ``eps_n`` the price is ``p_n = sum_{m<n} G(n - m) eps_m + noise`` and the
response and sign correlation ``R(l) = <eps_n (p_{n+l} - p_n)>``, ``C(j) = <eps_n eps_{n+j}>``
obey, for lags ``l >= 1``::

    R(l) = G(l) + sum_{j=1}^{l-1} G(l - j) C(j) + sum_{j>=1} [G(l + j) - G(j)] C(j)

:func:`propagator_response` evaluates this and :func:`fit_propagator` fits the power-law kernel
``G(l) = g0 (1 + l / l0)^(-beta)`` of the paper to measured ``R`` and ``C`` by Levenberg-
Marquardt.  The sum over ``j`` is truncated at the largest measured correlation lag, which biases
the fit when ``C`` decays slower than the window.

**Diffusion link.**  If ``C(l) ~ l^(-gamma)`` with ``0 < gamma < 1`` and ``G(l) ~ l^(-beta)`` then
a diffusive price needs ``2 beta + gamma = 1`` i.e. ``beta = (1 - gamma) / 2``
(:func:`propagator_exponent`; empirically ``gamma ~ 0.5``, ``beta ~ 0.25``).

Units: impacts in the units of ``sigma`` (fraction or price), trade sizes and volumes in shares,
lags in trades (or any common time step).  Nothing here looks ahead; estimators use the whole
sample they are given (in-sample calibration).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from vietquant.numerics import levenberg_marquardt

__all__ = [
    "PropagatorFit",
    "SqrtImpactFit",
    "TransientImpactPath",
    "diffusivity_residual",
    "fit_propagator",
    "fit_propagator_from_moments",
    "fit_sign_acf_exponent",
    "fit_square_root_impact",
    "power_law_propagator",
    "propagator_exponent",
    "propagator_response",
    "response_function",
    "sign_acf_exponent_from_propagator",
    "sign_autocorrelation",
    "sqrt_impact",
    "transient_impact_path",
]


def _num(name: str, value: object, low: float = -math.inf, *, open_low: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    out = float(value)
    if not math.isfinite(out) or out < low or (open_low and out <= low):
        bound = f"> {low:g}" if open_low else f">= {low:g}"
        raise ValueError(f"{name} must be a finite number {bound}")
    return out


# --------------------------------------------------------------------------- square root
def sqrt_impact(
    size: float, daily_volume: float, daily_vol: float, y: float = 1.0, delta: float = 0.5
) -> float:
    """``Y sigma (Q / V)^delta``: expected impact of a metaorder, in the units of ``daily_vol``."""
    q = _num("size", size, 0.0)
    v = _num("daily_volume", daily_volume, 0.0, open_low=True)
    s = _num("daily_vol", daily_vol, 0.0)
    return _num("y", y, 0.0) * s * (q / v) ** _num("delta", delta, 0.0)


@dataclass(frozen=True, slots=True)
class SqrtImpactFit:
    """OLS fit of ``ln(I/sigma) = ln Y + delta ln(Q/V)``.

    ``y = exp(log_y)``; ``stderr_*`` are the OLS standard errors (``delta`` fixed gives
    ``stderr_delta = 0``); ``residual_std`` is the log-residual standard deviation.
    """

    y: float
    delta: float
    log_y: float
    stderr_log_y: float
    stderr_delta: float
    r_squared: float
    residual_std: float
    n: int


def fit_square_root_impact(
    sizes: Sequence[float],
    daily_volumes: Sequence[float],
    daily_vols: Sequence[float],
    impacts: Sequence[float],
    fixed_delta: float | None = None,
) -> SqrtImpactFit:
    """Calibrate ``Y`` and ``delta`` by log-log OLS over metaorders.

    One entry per metaorder: ``sizes`` (shares), ``daily_volumes`` (shares), ``daily_vols``
    (return or price units) and realised ``impacts`` (same units as ``daily_vols``, positive).
    ``fixed_delta`` (for example 0.5) fits only ``Y`` as the geometric mean of
    ``I / (sigma (Q/V)^delta)``.  Needs at least 3 observations (2 with ``fixed_delta``) and,
    when ``delta`` is free, at least two distinct participation rates.
    """
    n = len(sizes)
    if not (len(daily_volumes) == len(daily_vols) == len(impacts) == n):
        raise ValueError("sizes, daily_volumes, daily_vols and impacts must have equal length")
    if n < (2 if fixed_delta is not None else 3):
        raise ValueError("too few metaorders for the regression")
    xs: list[float] = []
    ys: list[float] = []
    for q, v, s, i in zip(sizes, daily_volumes, daily_vols, impacts, strict=True):
        qq = _num("size", q, 0.0, open_low=True)
        vv = _num("daily_volume", v, 0.0, open_low=True)
        ss = _num("daily_vol", s, 0.0, open_low=True)
        ii = _num("impact", i, 0.0, open_low=True)
        xs.append(math.log(qq / vv))
        ys.append(math.log(ii / ss))
    if fixed_delta is not None:
        d = _num("fixed_delta", fixed_delta, 0.0)
        res = [y - d * x for x, y in zip(xs, ys, strict=True)]
        mean = math.fsum(res) / n
        ss_res = math.fsum((r - mean) ** 2 for r in res)
        sd = math.sqrt(ss_res / (n - 1))
        ybar = math.fsum(ys) / n
        ss_tot = math.fsum((y - ybar) ** 2 for y in ys)
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 1.0
        return SqrtImpactFit(math.exp(mean), d, mean, sd / math.sqrt(n), 0.0, r2, sd, n)
    xbar, ybar = math.fsum(xs) / n, math.fsum(ys) / n
    sxx = math.fsum((x - xbar) ** 2 for x in xs)
    if sxx <= 0.0:
        raise ValueError("participation rates Q/V are all equal: delta is not identified")
    slope = math.fsum((x - xbar) * (y - ybar) for x, y in zip(xs, ys, strict=True)) / sxx
    intercept = ybar - slope * xbar
    ss_res = math.fsum((y - intercept - slope * x) ** 2 for x, y in zip(xs, ys, strict=True))
    ss_tot = math.fsum((y - ybar) ** 2 for y in ys)
    s2 = ss_res / (n - 2)
    se_slope = math.sqrt(s2 / sxx)
    se_int = math.sqrt(s2 * (1.0 / n + xbar * xbar / sxx))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 1.0
    return SqrtImpactFit(
        math.exp(intercept), slope, intercept, se_int, se_slope, r2, math.sqrt(s2), n
    )


# ----------------------------------------------------------------------------- propagator
def power_law_propagator(g0: float, l0: float, beta: float) -> Callable[[float], float]:
    """Bouchaud et al. (2004) kernel ``G(l) = g0 (1 + l / l0)^(-beta)``."""
    g0 = _num("g0", g0, 0.0, open_low=True)
    l0 = _num("l0", l0, 0.0, open_low=True)
    beta = _num("beta", beta, 0.0)
    return lambda lag: g0 * (1.0 + lag / l0) ** (-beta)


def sign_autocorrelation(signs: Sequence[float], max_lag: int) -> list[float]:
    """Sample ``C(j) = <eps_n eps_{n+j}>`` for ``j = 0 .. max_lag`` (not demeaned).

    Signs are ``+1`` (buy) / ``-1`` (sell).  ``C(0) = 1`` for unit signs.  Each lag averages over
    the ``N - j`` available pairs.
    """
    if isinstance(max_lag, bool) or not isinstance(max_lag, int) or max_lag < 0:
        raise ValueError("max_lag must be a non-negative integer")
    n = len(signs)
    if n <= max_lag + 1:
        raise ValueError("need more than max_lag + 1 signs")
    eps = [_num("sign", s) for s in signs]
    return [
        math.fsum(eps[i] * eps[i + j] for i in range(n - j)) / (n - j) for j in range(max_lag + 1)
    ]


def response_function(
    signs: Sequence[float], returns: Sequence[float], max_lag: int
) -> list[float]:
    """Sample response ``R(l) = <eps_n (p_{n+l} - p_n)>`` for ``l = 1 .. max_lag``.

    ``returns[n] = p_{n+1} - p_n`` is the price change after trade ``n`` (same length as
    ``signs``).  Returns a list whose entry ``l - 1`` is ``R(l)``.
    """
    if isinstance(max_lag, bool) or not isinstance(max_lag, int) or max_lag < 1:
        raise ValueError("max_lag must be a positive integer")
    n = len(signs)
    if len(returns) != n:
        raise ValueError("signs and returns must have equal length")
    if n <= max_lag:
        raise ValueError("need more than max_lag observations")
    eps = [_num("sign", s) for s in signs]
    ret = [_num("return", r) for r in returns]
    cum = [0.0]
    for r in ret:
        cum.append(cum[-1] + r)
    return [
        math.fsum(eps[i] * (cum[i + lag] - cum[i]) for i in range(n - lag + 1)) / (n - lag + 1)
        for lag in range(1, max_lag + 1)
    ]


def propagator_response(
    kernel: Callable[[float], float], corr: Sequence[float], max_lag: int
) -> list[float]:
    """Model response ``R(l)``, ``l = 1 .. max_lag``, from the propagator ``G`` and ``C(j)``.

    ``corr[j] = C(j)`` for ``j = 0 .. J`` (``C(0)`` should be 1); correlations beyond ``J`` are
    taken as zero.
    """
    if len(corr) < 2:
        raise ValueError("corr needs C(0) and at least C(1)")
    if isinstance(max_lag, bool) or not isinstance(max_lag, int) or max_lag < 1:
        raise ValueError("max_lag must be a positive integer")
    big_j = len(corr) - 1
    out = []
    for lag in range(1, max_lag + 1):
        r = kernel(lag) * corr[0]
        r += math.fsum(kernel(lag - j) * corr[j] for j in range(1, min(lag - 1, big_j) + 1))
        r += math.fsum((kernel(lag + j) - kernel(j)) * corr[j] for j in range(1, big_j + 1))
        out.append(r)
    return out


@dataclass(frozen=True, slots=True)
class PropagatorFit:
    """Fitted ``G(l) = g0 (1 + l/l0)^(-beta)`` and the response-function residual norm."""

    g0: float
    l0: float
    beta: float
    rss: float
    converged: bool

    def kernel(self) -> Callable[[float], float]:
        return power_law_propagator(self.g0, self.l0, self.beta)


def fit_propagator_from_moments(
    response: Sequence[float],
    corr: Sequence[float],
    x0: tuple[float, float, float] | None = None,
) -> PropagatorFit:
    """Fit the power-law propagator to ``response[l-1] = R(l)`` given ``corr[j] = C(j)``.

    Minimises ``sum_l (R_model(l) - R(l))^2`` over ``(ln g0, ln l0, beta)`` with
    ``beta in [0, 3]`` by Levenberg-Marquardt, starting from ``x0 = (g0, l0, beta)`` (default:
    ``g0 = R(1)``, ``l0 = 1``, ``beta = 0.3``).  A flat response (``beta`` near 0) or a ``l0``
    outside the lag range is weakly identified; check ``converged`` and the residual.
    """
    r_obs = [_num("response", r) for r in response]
    c = [_num("corr", v) for v in corr]
    if len(r_obs) < 3:
        raise ValueError("need at least 3 response lags to fit 3 parameters")
    if len(c) < 2:
        raise ValueError("corr needs C(0) and at least C(1)")
    start = x0 if x0 is not None else (abs(r_obs[0]) or 1e-3, 1.0, 0.3)
    g0, l0, beta0 = (
        _num("x0", v, 0.0, open_low=True) if i < 2 else _num("x0", v, 0.0)
        for i, v in enumerate(start)
    )
    lags = len(r_obs)

    def resid(p: Sequence[float]) -> list[float]:
        ker = power_law_propagator(math.exp(p[0]), math.exp(p[1]), p[2])
        model = propagator_response(ker, c, lags)
        return [m - o for m, o in zip(model, r_obs, strict=True)]

    res = levenberg_marquardt(
        resid,
        [math.log(g0), math.log(l0), beta0],
        lower=[-30.0, -10.0, 0.0],
        upper=[30.0, 15.0, 3.0],
    )
    return PropagatorFit(
        math.exp(res.x[0]), math.exp(res.x[1]), res.x[2], 2.0 * res.cost, res.converged
    )


def fit_propagator(
    signs: Sequence[float],
    returns: Sequence[float],
    max_lag: int,
    corr_lags: int | None = None,
) -> PropagatorFit:
    """Fit the Bouchaud et al. propagator from trade signs and price changes.

    Estimates ``R(l)`` for ``l <= max_lag`` (:func:`response_function`) and ``C(j)`` for
    ``j <= corr_lags`` (default ``max_lag``), then :func:`fit_propagator_from_moments`.
    ``returns[n]`` is the price change after trade ``n`` in the units you want ``g0`` in
    (price or log-price per unit sign).  In-sample, O(N max_lag).
    """
    cl = max_lag if corr_lags is None else corr_lags
    resp = response_function(signs, returns, max_lag)
    corr = sign_autocorrelation(signs, cl)
    return fit_propagator_from_moments(resp, corr)


# ---------------------------------------------------------------------- gamma <-> beta
def propagator_exponent(gamma: float) -> float:
    """Diffusive propagator exponent ``beta = (1 - gamma) / 2`` for sign-ACF exponent ``gamma``.

    Requires ``0 <= gamma <= 1`` (long-memory order flow); ``gamma > 1`` has summable
    correlations and no power-law link.
    """
    g = _num("gamma", gamma, 0.0)
    if g > 1.0:
        raise ValueError("gamma must be in [0, 1]; gamma > 1 is short-memory order flow")
    return 0.5 * (1.0 - g)


def sign_acf_exponent_from_propagator(beta: float) -> float:
    """Inverse link ``gamma = 1 - 2 beta`` for ``0 <= beta <= 1/2``."""
    b = _num("beta", beta, 0.0)
    if b > 0.5:
        raise ValueError("beta must be in [0, 1/2] for the diffusion link")
    return 1.0 - 2.0 * b


def diffusivity_residual(beta: float, gamma: float) -> float:
    """``2 beta + gamma - 1``: zero for exactly diffusive prices, positive when over-impacting
    (price mean-reverts), negative when super-diffusive."""
    return 2.0 * _num("beta", beta, 0.0) + _num("gamma", gamma, 0.0) - 1.0


def fit_sign_acf_exponent(
    signs: Sequence[float], max_lag: int, min_lag: int = 1
) -> tuple[float, float]:
    """Exponent ``gamma`` of ``C(l) ~ A l^(-gamma)`` by log-log OLS on lags with ``C > 0``.

    Returns ``(gamma, A)`` using lags ``min_lag .. max_lag``; needs three positive lags.
    """
    corr = sign_autocorrelation(signs, max_lag)
    pts = [
        (math.log(j), math.log(corr[j])) for j in range(max(min_lag, 1), max_lag + 1) if corr[j] > 0
    ]
    if len(pts) < 3:
        raise ValueError("fewer than 3 positive autocorrelation lags: no power-law fit")
    n = len(pts)
    xb = math.fsum(p[0] for p in pts) / n
    yb = math.fsum(p[1] for p in pts) / n
    sxx = math.fsum((p[0] - xb) ** 2 for p in pts)
    slope = math.fsum((p[0] - xb) * (p[1] - yb) for p in pts) / sxx
    return -slope, math.exp(yb - slope * xb)


# ------------------------------------------------------------------- transient impact
@dataclass(frozen=True, slots=True)
class TransientImpactPath:
    """Impact before and after each trade and the total expected cost.

    ``impact_before[k]`` is the displacement just before trade ``k`` (decayed effect of earlier
    trades), ``impact_after[k]`` just after it; ``cost = sum_k x_k (before_k + G(0) f(x_k) / 2)``
    in price * shares.
    """

    times: list[float]
    impact_before: list[float]
    impact_after: list[float]
    cost: float


def transient_impact_path(
    trades: Sequence[float],
    times: Sequence[float],
    kernel: Callable[[float], float],
    shape: Callable[[float], float] | None = None,
) -> TransientImpactPath:
    """Displacement ``I(t) = sum_{t_j <= t} G(t - t_j) f(x_j)`` along a schedule.

    ``kernel`` is the decay ``G`` (price per share at lag 0 for linear ``f``), ``shape`` the
    trade-size map ``f`` (default ``f(x) = x``; for square-root impact use
    ``lambda x: math.copysign(abs(x) ** 0.5, x)``).  For linear ``f`` the cost equals the
    Gatheral-Schied-Slynko form ``(1/2) sum_ij x_i x_j G(|t_i - t_j|)``.  Trades are signed
    (positive buys) at non-decreasing ``times``; O(n^2).
    """
    if len(trades) != len(times) or not trades:
        raise ValueError("trades and times must be non-empty and of equal length")
    xs = [_num("trade", x) for x in trades]
    ts = [_num("time", t, 0.0) for t in times]
    if any(b < a for a, b in zip(ts, ts[1:], strict=False)):
        raise ValueError("times must be non-decreasing")
    f = shape if shape is not None else (lambda x: x)
    pushes = [f(x) for x in xs]
    g0 = kernel(0.0)
    before: list[float] = []
    after: list[float] = []
    cost = 0.0
    for k, t in enumerate(ts):
        b = math.fsum(kernel(t - ts[j]) * pushes[j] for j in range(k))
        a = b + g0 * pushes[k]
        before.append(b)
        after.append(a)
        cost += xs[k] * (b + 0.5 * g0 * pushes[k])
    return TransientImpactPath(ts, before, after, cost)
