"""Mean-reversion estimation and optimal trading thresholds for Ornstein–Uhlenbeck spreads.

The spread follows ``dX = kappa (theta - X) dt + sigma dW`` (``kappa`` is the reversion speed in
1/time, ``theta`` the long-run mean in spread units, ``sigma`` the diffusion in spread units per
square root of time).  Thresholds are in spread units, times are in the unit of ``1/kappa``.

* :func:`fit_ou_mle`: exact-transition (Vasicek) maximum likelihood conditional on ``X_0``,
  with delta-method standard errors and the half-life ``ln 2 / kappa`` (Uhlenbeck & Ornstein,
  *Phys. Rev.* 36, 1930, DOI 10.1103/PhysRev.36.823).
* Bertram (*Physica A* 389(11), 2010, 2234–2243, DOI 10.1016/j.physa.2010.01.045), "Analytic
  solutions for optimal statistical arbitrage trading": buy at ``a``, sell at ``m``, pay a cost
  per round trip; the symmetric thresholds that maximise the long-run return rate or the Sharpe
  ratio.  The expected cycle time uses ``erfi`` and its variance the series with the
  digamma-weighted sums of the paper (the constants follow from the first-passage-time
  moment equations; they were checked against numerical integration of those equations).
* Leung & Li, "Optimal mean reversion trading with transaction costs and stop-loss exit",
  *Int. J. Theoretical and Applied Finance* 18(3), 2015, DOI 10.1142/S021902491550020X
  (arXiv:1411.5062): optimal exit ``b*`` and entry ``d*`` levels maximising the expected
  discounted payoff net of costs, with an optional stop-loss that turns the entry region into an
  interval ``[a_L, d_L]``.  The solutions come from the value-matching and smooth-pasting
  conditions with the Laplace-transform functions ``F`` and ``G``, evaluated by adaptive
  quadrature and solved with ``brentq``.
* Avellaneda & Lee, "Statistical arbitrage in the US equities market", *Quantitative Finance*
  10(7), 2010, 761–782, DOI 10.1080/14697680903124632: the residual-based s-score and its
  entry/exit rules.

Causality: the estimators and thresholds use only what they are given.  :func:`fit_ou_mle` and
the threshold solvers are whole-sample calibrations: a threshold derived from parameters fitted
on the full history looks ahead in a backtest.  :func:`ou_sscore` and
:func:`factor_residual_sscores` use only the trailing window ending at each date (causal), and
:func:`sscore_positions` maps each date's s-score to the position held after that date's close.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from vietquant.numerics import RootError, brentq, dawson, erfi, lstsq, quad
from vietquant.stats._validate import finite_series, int_at_least

_LOG_2PI = math.log(2.0 * math.pi)
_EULER_GAMMA = 0.5772156649015329


def _positive(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not value > 0.0:
        raise ValueError(f"{name} must be a positive number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


def _finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return float(value)


# ---------------------------------------------------------------------------------------------
# Exact OU maximum likelihood
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class OUFit:
    """Exact-transition OU maximum-likelihood estimate (conditional on the first observation).

    ``kappa``, ``theta``, ``sigma`` as in the module docstring, ``half_life = ln 2 / kappa`` in
    time units (``dt`` times the number of steps), ``stationary_std = sigma / sqrt(2 kappa)``.
    ``se_*`` are asymptotic standard errors from the inverse observed information
    (delta method from the closed-form regression), and ``cov`` the 3 x 3 covariance of
    ``(kappa, theta, sigma)``.  ``loglik`` is the Gaussian log-likelihood of ``x[1:]`` given
    ``x[0]``; ``nobs`` the number of transitions; ``phi = exp(-kappa dt)`` the AR(1) coefficient.
    Whole-sample estimator (look-ahead if used inside a backtest).
    """

    kappa: float
    theta: float
    sigma: float
    half_life: float
    stationary_std: float
    se_kappa: float
    se_theta: float
    se_sigma: float
    se_half_life: float
    cov: list[list[float]]
    loglik: float
    nobs: int
    dt: float
    phi: float


def ou_loglik(
    x: Sequence[float], kappa: float, theta: float, sigma: float, dt: float = 1.0
) -> float:
    """Exact-transition OU log-likelihood of ``x[1:]`` given ``x[0]`` (sampling step ``dt``)."""
    values = finite_series(x, "x", minimum=2)
    _positive(kappa, "kappa")
    _positive(sigma, "sigma")
    _positive(dt, "dt")
    _finite(theta, "theta")
    phi = math.exp(-kappa * dt)
    var = sigma * sigma * (1.0 - phi * phi) / (2.0 * kappa)
    total = 0.0
    for prev, cur in zip(values, values[1:], strict=False):
        mean = theta + (prev - theta) * phi
        total += (cur - mean) ** 2
    n = len(values) - 1
    return -0.5 * (n * (_LOG_2PI + math.log(var)) + total / var)


def fit_ou_mle(x: Sequence[float], dt: float = 1.0) -> OUFit:
    """Exact OU maximum likelihood with standard errors and half-life.

    ``x`` is the spread level sampled every ``dt`` (any consistent time unit).  Because the OU
    transition is Gaussian, ``x[t+1] = a + phi x[t] + e``, the likelihood is maximised in closed
    form by ordinary least squares on the pairs ``(x[t], x[t+1])`` (``phi = exp(-kappa dt)``,
    ``a = theta (1 - phi)``, ``Var(e) = sigma^2 (1 - phi^2) / (2 kappa)``) -- no Euler
    discretisation bias.  Standard errors use ``Cov(a, phi) = v (X'X)^-1`` and
    ``Var(v) = 2 v^2 / n`` propagated by the delta method.  Needs at least 10 observations and a
    sample ``phi`` in ``(0, 1)``; otherwise ``ValueError`` (no mean reversion detected, or an
    oscillating series whose ``kappa`` is undefined).
    """
    values = finite_series(x, "x", minimum=10)
    _positive(dt, "dt")
    n = len(values) - 1
    prev, nxt = values[:-1], values[1:]
    mean_p, mean_n = sum(prev) / n, sum(nxt) / n
    sxx = sum((p - mean_p) ** 2 for p in prev)
    sxy = sum((p - mean_p) * (q - mean_n) for p, q in zip(prev, nxt, strict=True))
    if sxx <= 1e-24 * n * mean_p**2 or sxx <= 0.0:
        raise ValueError("x is (numerically) constant")
    phi = sxy / sxx
    a = mean_n - phi * mean_p
    if not 0.0 < phi < 1.0:
        raise ValueError(
            f"estimated AR(1) coefficient {phi:.6g} is outside (0, 1): the series shows no "
            "mean reversion (or alternates in sign), so an OU model is not identified"
        )
    rss = sum((b - a - phi * p) ** 2 for p, b in zip(prev, nxt, strict=True))
    v = rss / n
    if v <= 0.0:
        raise ValueError("zero residual variance: the series follows an exact AR(1) line")
    kappa = -math.log(phi) / dt
    theta = a / (1.0 - phi)
    sigma = math.sqrt(2.0 * kappa * v / (1.0 - phi * phi))
    # Centred regression: mean_n and phi are uncorrelated with variances v / n and v / sxx, and
    # Var(v) = 2 v^2 / n (all independent).  theta = (mean_n - phi mean_p) / (1 - phi).
    cov_ab = [[v / n, 0.0], [0.0, v / sxx]]
    var_v = 2.0 * v * v / n
    # Jacobian of (kappa, theta, sigma) wrt (mean_n, phi, v).
    dk_dphi = -1.0 / (phi * dt)
    dtheta_da = 1.0 / (1.0 - phi)
    dtheta_dphi = (mean_n - mean_p) / (1.0 - phi) ** 2
    dlns_dphi = 0.5 * dk_dphi / kappa + phi / (1.0 - phi * phi)
    dlns_dv = 0.5 / v
    jac = [
        [0.0, dk_dphi, 0.0],
        [dtheta_da, dtheta_dphi, 0.0],
        [0.0, sigma * dlns_dphi, sigma * dlns_dv],
    ]
    cov_in = [
        [cov_ab[0][0], cov_ab[0][1], 0.0],
        [cov_ab[1][0], cov_ab[1][1], 0.0],
        [0.0, 0.0, var_v],
    ]
    cov = [
        [
            sum(jac[i][p] * cov_in[p][q] * jac[j][q] for p in range(3) for q in range(3))
            for j in range(3)
        ]
        for i in range(3)
    ]
    se_kappa = math.sqrt(cov[0][0])
    loglik = -0.5 * n * (_LOG_2PI + math.log(v) + 1.0)
    return OUFit(
        kappa=kappa,
        theta=theta,
        sigma=sigma,
        half_life=math.log(2.0) / kappa,
        stationary_std=sigma / math.sqrt(2.0 * kappa),
        se_kappa=se_kappa,
        se_theta=math.sqrt(cov[1][1]),
        se_sigma=math.sqrt(cov[2][2]),
        se_half_life=math.log(2.0) / kappa**2 * se_kappa,
        cov=cov,
        loglik=loglik,
        nobs=n,
        dt=dt,
        phi=phi,
    )


# ---------------------------------------------------------------------------------------------
# Bertram (2010)
# ---------------------------------------------------------------------------------------------
def _bertram_args(kappa: float, theta: float, sigma: float) -> tuple[float, float, float]:
    return _positive(kappa, "kappa"), _finite(theta, "theta"), _positive(sigma, "sigma")


def bertram_expected_cycle_time(
    entry: float, exit: float, kappa: float, theta: float, sigma: float
) -> float:
    """Expected length of one trading cycle ``entry -> exit -> entry`` (Bertram 2010, eq. 9).

    ``(pi / kappa) [erfi((exit - theta) sqrt(kappa) / sigma) - erfi((entry - theta) sqrt(kappa) /
    sigma)]`` in time units; ``entry < exit``.  Pure function; ``inf`` when ``erfi`` overflows
    (thresholds beyond about 26 stationary-scale units).
    """
    kappa, theta, sigma = _bertram_args(kappa, theta, sigma)
    if not entry < exit:
        raise ValueError("entry must be below exit")
    s = math.sqrt(kappa) / sigma
    return math.pi / kappa * (erfi((exit - theta) * s) - erfi((entry - theta) * s))


def _bertram_series(y: float) -> tuple[float, float]:
    """``(w1(y), w2(y))`` of Bertram (2010, eq. 10), by positive-term series (no cancellation).

    ``w1 = (sum_{k even} G(k/2) y^k / k!) (sum_{k odd} G(k/2) y^k / k!)`` (the difference of the
    squared half-sums of the paper) and ``w2 = sum_k (psi(k - 1/2) - psi(1)) G(k - 1/2)
    y^(2k-1) / (2k-1)!``, with ``psi(k - 1/2) - psi(1) = -2 ln 2 + sum_{j<k} 2 / (2j - 1)``.
    """
    if y == 0.0:
        return 0.0, 0.0
    ay = abs(y)
    if ay > 36.0:
        raise ValueError("threshold too far from theta: the variance series overflows")
    sign = 1.0 if y > 0.0 else -1.0
    log_y = math.log(ay)
    even = odd = 0.0
    k = 1
    while True:
        term = math.exp(math.lgamma(k / 2.0) + k * log_y - math.lgamma(k + 1.0))
        if k % 2 == 0:
            even += term
        else:
            odd += term
        if k > ay * ay + 10 and term < 1e-17 * (even + odd):
            break
        k += 1
    total = 0.0
    harmonic = 0.0
    k = 1
    while True:
        term = (harmonic - 2.0 * math.log(2.0)) * math.exp(
            math.lgamma(k - 0.5) + (2 * k - 1) * log_y - math.lgamma(2 * k)
        )
        total += term
        if k > ay * ay + 10 and abs(term) < 1e-17 * abs(total):
            break
        harmonic += 2.0 / (2 * k - 1)
        k += 1
    return sign * even * odd, sign * total


def bertram_cycle_time_variance(
    entry: float, exit: float, kappa: float, theta: float, sigma: float
) -> float:
    """Variance of the cycle time ``entry -> exit -> entry`` (Bertram 2010, eq. 10), time^2.

    Sum of the variances of the two independent first-passage legs.  Evaluated with the series
    ``w1``, ``w2`` of the paper at ``2 (level - theta) sqrt(kappa) / sigma``.
    """
    kappa, theta, sigma = _bertram_args(kappa, theta, sigma)
    if not entry < exit:
        raise ValueError("entry must be below exit")
    s = 2.0 * math.sqrt(kappa) / sigma
    w1_m, w2_m = _bertram_series((exit - theta) * s)
    w1_a, w2_a = _bertram_series((entry - theta) * s)
    return (w1_m - w1_a - w2_m + w2_a) / (kappa * kappa)


def bertram_return_rate(
    entry: float, exit: float, cost: float, kappa: float, theta: float, sigma: float
) -> float:
    """Long-run profit per unit time ``(exit - entry - cost) / E[cycle time]`` (Bertram eq. 5).

    ``cost`` is the total round-trip cost in spread units, subtracted once per cycle.
    """
    _finite(cost, "cost")
    cycle = bertram_expected_cycle_time(entry, exit, kappa, theta, sigma)
    return (exit - entry - cost) / cycle


def bertram_sharpe_ratio(
    entry: float,
    exit: float,
    cost: float,
    kappa: float,
    theta: float,
    sigma: float,
    risk_free_rate: float = 0.0,
) -> float:
    """Sharpe ratio ``(rate - risk_free_rate) / sd`` of the renewal-reward profit (Bertram eq. 15).

    ``rate`` is :func:`bertram_return_rate` (spread units per time), the standard deviation of
    the long-run profit rate is ``|exit - entry - cost| sqrt(Var[T] / E[T]^3)`` and
    ``risk_free_rate`` is the risk-free profit per unit time in the same spread units.
    """
    _finite(risk_free_rate, "risk_free_rate")
    cycle = bertram_expected_cycle_time(entry, exit, kappa, theta, sigma)
    var = bertram_cycle_time_variance(entry, exit, kappa, theta, sigma)
    gross = exit - entry - cost
    sd = abs(gross) * math.sqrt(var / cycle**3)
    return (gross / cycle - risk_free_rate) / sd


@dataclass(frozen=True, slots=True)
class BertramThresholds:
    """Optimal symmetric thresholds: buy at ``entry`` and sell at ``exit = 2 theta - entry``.

    ``return_rate`` (spread units per time), ``cycle_time`` (expected) and ``cycle_variance``
    describe the strategy at those thresholds; ``sharpe`` is its Sharpe ratio for the
    ``risk_free_rate`` that was used (0 for the return-rate maximiser).
    """

    entry: float
    exit: float
    return_rate: float
    cycle_time: float
    cycle_variance: float
    sharpe: float
    criterion: str


def bertram_optimal_return(
    kappa: float, sigma: float, theta: float = 0.0, cost: float = 0.0
) -> BertramThresholds:
    """Symmetric thresholds maximising the long-run return rate (Bertram 2010, eq. 13).

    With ``d = theta - entry`` the first-order condition is
    ``2 d - cost = (2 sigma / sqrt(kappa)) Dawson(d sqrt(kappa) / sigma)`` (the paper's
    ``exp(kappa d^2 / sigma^2) (2 d - cost) = sigma sqrt(pi / kappa) erfi(d sqrt(kappa) /
    sigma)`` divided by ``exp``); its unique root above ``cost / 2`` is found by ``brentq``.
    ``cost`` (round-trip, spread units) must be positive: at zero cost the optimum is the
    degenerate ``entry = exit = theta`` limit.  Calibrated thresholds from whole-sample
    parameters look ahead.
    """
    kappa, theta, sigma = _bertram_args(kappa, theta, sigma)
    cost = _positive(cost, "cost")
    root_k = math.sqrt(kappa)

    def foc(d: float) -> float:
        return 2.0 * d - cost - 2.0 * sigma / root_k * dawson(d * root_k / sigma)

    lo = cost / 2.0
    hi = lo + sigma / root_k
    for _ in range(60):
        if foc(hi) > 0.0:
            break
        hi = lo + 2.0 * (hi - lo)
    else:
        raise RootError("bertram_optimal_return: no root found")
    d = brentq(foc, lo, hi, xtol=1e-14)
    return _bertram_summary(theta - d, theta + d, cost, kappa, theta, sigma, 0.0, "return")


def _bertram_summary(
    entry: float,
    exit_: float,
    cost: float,
    kappa: float,
    theta: float,
    sigma: float,
    risk_free_rate: float,
    criterion: str,
) -> BertramThresholds:
    cycle = bertram_expected_cycle_time(entry, exit_, kappa, theta, sigma)
    var = bertram_cycle_time_variance(entry, exit_, kappa, theta, sigma)
    sharpe = bertram_sharpe_ratio(entry, exit_, cost, kappa, theta, sigma, risk_free_rate)
    return BertramThresholds(
        entry, exit_, (exit_ - entry - cost) / cycle, cycle, var, sharpe, criterion
    )


def bertram_optimal_sharpe(
    kappa: float,
    sigma: float,
    theta: float = 0.0,
    cost: float = 0.0,
    risk_free_rate: float = 0.0,
) -> BertramThresholds:
    """Symmetric thresholds maximising the Sharpe ratio (Bertram 2010, Section 4).

    Maximises :func:`bertram_sharpe_ratio` over ``d = theta - entry`` in ``(cost / 2, ...)`` by a
    grid scan followed by golden-section refinement.  ``risk_free_rate`` (spread units per
    time) must be positive: with zero risk-free rate the ratio equals ``sqrt(E[T] / Var[T])``
    and is largest as the profit per trade shrinks to zero, so the problem has no interior
    optimum.  ``cost >= 0``.  The maximiser is located to about 1e-8 relative accuracy in ``d``.
    """
    kappa, theta, sigma = _bertram_args(kappa, theta, sigma)
    cost = _finite(cost, "cost")
    if cost < 0.0:
        raise ValueError("cost must be non-negative")
    risk_free_rate = _positive(risk_free_rate, "risk_free_rate")
    scale = sigma / math.sqrt(kappa)
    lo = max(cost / 2.0, 1e-9 * scale)
    hi = max(cost / 2.0, 0.0) + 6.0 * scale

    def sharpe(d: float) -> float:
        return bertram_sharpe_ratio(theta - d, theta + d, cost, kappa, theta, sigma, risk_free_rate)

    n_grid = 240
    grid = [lo + (hi - lo) * (i + 0.5) / n_grid for i in range(n_grid)]
    values = [sharpe(d) for d in grid]
    best = max(range(n_grid), key=lambda i: values[i])
    if best in {0, n_grid - 1}:
        raise RootError(
            "bertram_optimal_sharpe: the Sharpe ratio has no interior maximum in the searched "
            "range (try a larger risk_free_rate)"
        )
    a, b = grid[best - 1], grid[best + 1]
    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
    c, d_ = b - inv_phi * (b - a), a + inv_phi * (b - a)
    fc, fd = sharpe(c), sharpe(d_)
    for _ in range(200):
        if abs(b - a) <= 1e-11 * (1.0 + abs(a)):
            break
        if fc > fd:
            b, d_, fd = d_, c, fc
            c = b - inv_phi * (b - a)
            fc = sharpe(c)
        else:
            a, c, fc = c, d_, fd
            d_ = a + inv_phi * (b - a)
            fd = sharpe(d_)
    d_star = 0.5 * (a + b)
    return _bertram_summary(
        theta - d_star, theta + d_star, cost, kappa, theta, sigma, risk_free_rate, "sharpe"
    )


# ---------------------------------------------------------------------------------------------
# Leung & Li (2015)
# ---------------------------------------------------------------------------------------------
def _ou_integral(s: float, w: float) -> float:
    """``int_0^inf u^(s-1) exp(w u - u^2/2) du`` for ``s > 0``."""
    if s >= 1.0:
        peak = 0.5 * (w + math.sqrt(w * w + 4.0 * (s - 1.0)))
        peak = max(peak, 0.0)

        def f(u: float) -> float:
            if u <= 0.0:
                return 1.0 if s == 1.0 else 0.0
            return math.exp((s - 1.0) * math.log(u) + w * u - 0.5 * u * u)

        return quad(f, 0.0, peak) + quad(f, peak, peak + 12.0)

    def f0(u: float) -> float:
        return u ** (s - 1.0) * math.expm1(w * u - 0.5 * u * u)

    def tail(u: float) -> float:
        return math.exp((s - 1.0) * math.log(u) + w * u - 0.5 * u * u)

    top = max(1.0, w) + 12.0
    return quad(f0, 0.0, 1.0) + 1.0 / s + quad(tail, 1.0, top)


def _ou_scale(kappa: float, sigma: float) -> float:
    return math.sqrt(2.0 * kappa) / sigma


def leung_li_f(
    x: float, kappa: float, theta: float, sigma: float, rate: float, derivative: int = 0
) -> float:
    """Increasing solution ``F`` of ``sigma^2/2 f'' + kappa (theta - x) f' = rate f`` (Leung & Li).

    ``F(x) = int_0^inf u^(rate/kappa - 1) exp(sqrt(2 kappa / sigma^2) (x - theta) u - u^2/2) du``;
    ``derivative`` 0, 1 or 2 returns ``F``, ``F'`` or ``F''`` (exact, differentiating under the
    integral).  ``rate`` is the discount rate per unit time.
    """
    kappa, theta, sigma = _bertram_args(kappa, theta, sigma)
    rate = _positive(rate, "rate")
    if derivative not in {0, 1, 2}:
        raise ValueError("derivative must be 0, 1 or 2")
    k = _ou_scale(kappa, sigma)
    return k**derivative * _ou_integral(rate / kappa + derivative, k * (_finite(x, "x") - theta))


def leung_li_g(
    x: float, kappa: float, theta: float, sigma: float, rate: float, derivative: int = 0
) -> float:
    """Decreasing solution ``G`` of the same ODE; ``G(x) = F`` with ``x - theta`` negated."""
    kappa, theta, sigma = _bertram_args(kappa, theta, sigma)
    rate = _positive(rate, "rate")
    if derivative not in {0, 1, 2}:
        raise ValueError("derivative must be 0, 1 or 2")
    k = _ou_scale(kappa, sigma)
    return (-k) ** derivative * _ou_integral(
        rate / kappa + derivative, k * (theta - _finite(x, "x"))
    )


def _scan_root(
    f: Callable[[float], float], lo: float, hi: float, steps: int, *, from_top: bool = True
) -> float | None:
    """First sign change of ``f`` scanning ``[lo, hi]`` (from the top by default), refined."""
    pts = [lo + (hi - lo) * i / steps for i in range(steps + 1)]
    if from_top:
        pts.reverse()
    prev_x, prev_f = pts[0], f(pts[0])
    for x in pts[1:]:
        cur = f(x)
        if prev_f == 0.0:
            return prev_x
        if (prev_f > 0.0) != (cur > 0.0):
            return brentq(f, min(prev_x, x), max(prev_x, x), xtol=1e-13)
        prev_x, prev_f = x, cur
    return None


class NoProfitableEntryError(ValueError):
    """No entry level above the stop-loss has a positive expected net payoff."""


@dataclass(frozen=True, slots=True)
class LeungLiThresholds:
    """Optimal OU trading levels of Leung & Li (2015).

    ``exit`` is ``b*`` (liquidate a long position once ``X >= b*``; no stop-loss) and ``entry``
    is ``d*`` (enter once ``X <= d*``).  With a stop-loss ``stop_loss = L``: ``stop_exit`` is
    ``b_L`` (take profit), and the optimal entry region is ``[stop_entry_low, stop_entry_high]``
    (``a_L``, ``d_L``), not a half-line, because entering right above ``L`` is likely to be
    stopped out.  ``stop_loss``, ``stop_exit`` and the entry interval are ``None`` when no
    ``stop_loss`` was given; ``stop_entry_low`` / ``stop_entry_high`` are also ``None`` when no
    profitable entry exists above the stop-loss (``stop_exit`` is then still set).  A stop-loss
    at or above ``L*`` has no delay region and raises ``ValueError``.
    """

    exit: float
    entry: float
    stop_loss: float | None
    stop_exit: float | None
    stop_entry_low: float | None
    stop_entry_high: float | None


def _fg(kappa: float, theta: float, sigma: float, rate: float):  # noqa: ANN202
    def f(x: float, d: int = 0) -> float:
        return leung_li_f(x, kappa, theta, sigma, rate, d)

    def g(x: float, d: int = 0) -> float:
        return leung_li_g(x, kappa, theta, sigma, rate, d)

    return f, g


def _ou_parameters(
    kappa: float, theta: float, sigma: float, rate: float, cost: float
) -> tuple[float, float, float, float, float]:
    kappa, theta, sigma = _bertram_args(kappa, theta, sigma)
    return kappa, theta, sigma, _positive(rate, "rate"), _finite(cost, "cost")


def leung_li_exit_level(
    kappa: float, theta: float, sigma: float, rate: float, cost: float
) -> float:
    """Optimal liquidation level ``b*``: the root of ``F(b) = (b - cost) F'(b)`` (Leung & Li).

    ``cost`` is the selling cost in spread units (may be 0 or negative).  ``V(x) = (b* - cost)
    F(x) / F(b*)`` below ``b*`` and ``x - cost`` above it.  Value matching holds by
    construction and the equation is the smooth-pasting condition ``V'(b*) = 1``.
    """
    kappa, theta, sigma, rate, cost = _ou_parameters(kappa, theta, sigma, rate, cost)
    f, _ = _fg(kappa, theta, sigma, rate)
    scale = sigma / math.sqrt(2.0 * kappa)

    def smooth_pasting(b: float) -> float:
        return f(b) - (b - cost) * f(b, 1)

    lo = cost
    hi = max(cost, theta) + scale
    for _ in range(80):
        if smooth_pasting(hi) < 0.0:
            break
        hi += scale
    else:
        raise RootError("leung_li_exit_level: no sign change found")
    return brentq(smooth_pasting, lo, hi, xtol=1e-13)


def leung_li_exit_value(
    x: float, kappa: float, theta: float, sigma: float, rate: float, cost: float
) -> float:
    """Value ``V(x) = sup E[exp(-rate tau) (X_tau - cost)]`` of holding the position at ``x``."""
    b = leung_li_exit_level(kappa, theta, sigma, rate, cost)
    if x >= b:
        return x - cost
    f, _ = _fg(kappa, theta, sigma, rate)
    return (b - cost) * f(x) / f(b)


def leung_li_entry_level(
    kappa: float,
    theta: float,
    sigma: float,
    rate: float,
    cost: float,
    entry_rate: float | None = None,
    entry_cost: float | None = None,
) -> float:
    """Optimal entry level ``d*`` (Leung & Li 2015, Theorem 4.4): enter when ``X <= d*``.

    Root of ``G^(d) (V'(d) - 1) = G^'(d) (V(d) - d - entry_cost)`` where ``V`` is the exit value
    with ``rate``/``cost`` and ``G^`` uses ``entry_rate`` (default: ``rate``); ``entry_cost``
    defaults to ``cost``.  Smooth pasting
    of ``J(x) = (V(d*) - d* - entry_cost) G^(x) / G^(d*)`` onto ``V(x) - x - entry_cost``.
    """
    kappa, theta, sigma, rate, cost = _ou_parameters(kappa, theta, sigma, rate, cost)
    entry_rate = rate if entry_rate is None else _positive(entry_rate, "entry_rate")
    entry_cost = cost if entry_cost is None else _finite(entry_cost, "entry_cost")
    b = leung_li_exit_level(kappa, theta, sigma, rate, cost)
    f, _ = _fg(kappa, theta, sigma, rate)
    _, g_hat = _fg(kappa, theta, sigma, entry_rate)
    fb = f(b)
    scale = sigma / math.sqrt(2.0 * kappa)

    def v(x: float) -> float:
        return (b - cost) * f(x) / fb

    def dv(x: float) -> float:
        return (b - cost) * f(x, 1) / fb

    def gain(x: float) -> float:
        return v(x) - x - entry_cost

    def smooth_pasting(d: float) -> float:
        return g_hat(d) * (dv(d) - 1.0) - g_hat(d, 1) * gain(d)

    # gain(x) is positive far to the left and negative at b: d_bar is its unique zero.
    hi = b
    lo = b - scale
    for _ in range(80):
        if gain(lo) > 0.0:
            break
        lo -= scale
    else:
        raise RootError("leung_li_entry_level: no profitable entry (gain never positive)")
    d_bar = brentq(gain, lo, hi, xtol=1e-13)
    left = d_bar - scale
    for _ in range(80):
        if smooth_pasting(left) > 0.0:
            break
        left -= scale
    else:
        raise RootError("leung_li_entry_level: no sign change found")
    return brentq(smooth_pasting, left, d_bar, xtol=1e-13)


def _stop_loss_coefficients(
    b: float,
    stop: float,
    f,
    g,
    cost: float,  # noqa: ANN001
) -> tuple[float, float]:
    det = f(b) * g(stop) - f(stop) * g(b)
    c_coef = ((b - cost) * g(stop) - (stop - cost) * g(b)) / det
    d_coef = ((stop - cost) * f(b) - (b - cost) * f(stop)) / det
    return c_coef, d_coef


def leung_li_stop_loss_exit_level(
    kappa: float, theta: float, sigma: float, rate: float, cost: float, stop_loss: float
) -> float:
    """Optimal take-profit level ``b_L`` when the position is stopped out at ``stop_loss`` (< b_L).

    On ``(L, b_L)`` the value is ``V_L(x) = C F(x) + D G(x)`` with ``V_L(L) = L - cost`` and
    ``V_L(b_L) = b_L - cost`` (value matching, which fixes ``C`` and ``D``); ``b_L`` solves the
    smooth-pasting equation ``V_L'(b_L) = 1`` (Leung & Li 2015, Theorem 5.1).  If ``stop_loss
    >= L* = (kappa theta + rate cost) / (kappa + rate)`` immediate liquidation is optimal and
    ``ValueError`` is raised.  ``b_L`` is decreasing in ``stop_loss``.
    """
    kappa, theta, sigma, rate, cost = _ou_parameters(kappa, theta, sigma, rate, cost)
    stop = _finite(stop_loss, "stop_loss")
    critical = (kappa * theta + rate * cost) / (kappa + rate)
    if stop >= critical:
        raise ValueError(
            f"stop_loss {stop} >= L* = {critical:.6g}: the delay region is empty and immediate "
            "liquidation (value x - cost) is optimal"
        )
    f, g = _fg(kappa, theta, sigma, rate)
    scale = sigma / math.sqrt(2.0 * kappa)

    def residual(b: float) -> float:
        c_coef, d_coef = _stop_loss_coefficients(b, stop, f, g, cost)
        return c_coef * f(b, 1) + d_coef * g(b, 1) - 1.0

    root = _scan_root(
        residual, critical + 1e-6 * scale, critical + 12.0 * scale, 96, from_top=False
    )
    if root is None:
        raise RootError("leung_li_stop_loss_exit_level: no sign change found")
    return root


def leung_li_stop_loss_entry_interval(
    kappa: float,
    theta: float,
    sigma: float,
    rate: float,
    cost: float,
    stop_loss: float,
    entry_rate: float | None = None,
    entry_cost: float | None = None,
) -> tuple[float, float]:
    """Optimal entry interval ``[a_L, d_L]`` with a stop-loss (Leung & Li 2015, Theorem 5.5).

    Enter when ``X`` is in the interval.  ``d_L`` solves ``G^(d)(V_L'(d) - 1) = G^'(d)(V_L(d) - d
    - entry_cost)`` and ``a_L`` the same equation with ``F^``, both on ``(L, b_L)``.  Raises
    ``ValueError`` when ``sup_x (V_L(x) - x - entry_cost) <= 0`` (no profitable entry above the
    stop-loss).
    """
    kappa, theta, sigma, rate, cost = _ou_parameters(kappa, theta, sigma, rate, cost)
    entry_rate = rate if entry_rate is None else _positive(entry_rate, "entry_rate")
    entry_cost = cost if entry_cost is None else _finite(entry_cost, "entry_cost")
    stop = _finite(stop_loss, "stop_loss")
    b = leung_li_stop_loss_exit_level(kappa, theta, sigma, rate, cost, stop)
    f, g = _fg(kappa, theta, sigma, rate)
    f_hat, g_hat = _fg(kappa, theta, sigma, entry_rate)
    c_coef, d_coef = _stop_loss_coefficients(b, stop, f, g, cost)

    def v(x: float) -> float:
        return c_coef * f(x) + d_coef * g(x)

    def dv(x: float) -> float:
        return c_coef * f(x, 1) + d_coef * g(x, 1)

    def gain(x: float) -> float:
        return v(x) - x - entry_cost

    span = b - stop
    grid = [stop + span * i / 200 for i in range(1, 200)]
    if max(gain(x) for x in grid) <= 0.0:
        raise NoProfitableEntryError(
            "no profitable entry above the stop-loss: sup (V_L(x) - x - cost) <= 0"
        )

    def sp_g(d: float) -> float:
        return g_hat(d) * (dv(d) - 1.0) - g_hat(d, 1) * gain(d)

    def sp_f(a: float) -> float:
        return f_hat(a) * (dv(a) - 1.0) - f_hat(a, 1) * gain(a)

    d_root = _scan_root(sp_g, stop + 1e-6 * span, b - 1e-6 * span, 200, from_top=True)
    if d_root is None:
        raise RootError("leung_li_stop_loss_entry_interval: no upper entry level found")
    a_root = _scan_root(sp_f, stop + 1e-6 * span, d_root, 200, from_top=True)
    if a_root is None:
        raise RootError("leung_li_stop_loss_entry_interval: no lower entry level found")
    return a_root, d_root


def leung_li_thresholds(
    kappa: float,
    theta: float,
    sigma: float,
    rate: float,
    cost: float,
    *,
    entry_rate: float | None = None,
    entry_cost: float | None = None,
    stop_loss: float | None = None,
) -> LeungLiThresholds:
    """All Leung & Li (2015) levels for one OU spread (see :class:`LeungLiThresholds`).

    ``rate`` and ``cost`` are the discount rate (per time unit) and selling cost; the entry
    problem uses ``entry_rate`` and ``entry_cost`` (default: the same).  Costs are in spread
    units.  Thresholds from whole-sample parameters look ahead in a backtest.
    """
    exit_level = leung_li_exit_level(kappa, theta, sigma, rate, cost)
    entry_level = leung_li_entry_level(kappa, theta, sigma, rate, cost, entry_rate, entry_cost)
    if stop_loss is None:
        return LeungLiThresholds(exit_level, entry_level, None, None, None, None)
    stop_exit = leung_li_stop_loss_exit_level(kappa, theta, sigma, rate, cost, stop_loss)
    try:
        low, high = leung_li_stop_loss_entry_interval(
            kappa, theta, sigma, rate, cost, stop_loss, entry_rate, entry_cost
        )
    except NoProfitableEntryError:
        return LeungLiThresholds(exit_level, entry_level, stop_loss, stop_exit, None, None)
    return LeungLiThresholds(exit_level, entry_level, stop_loss, stop_exit, low, high)


# ---------------------------------------------------------------------------------------------
# Avellaneda-Lee s-score
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class SScore:
    """Avellaneda–Lee OU fit of a cumulative residual and its s-score (causal given the window).

    ``kappa`` is annualised (``-ln b * trading_days``), ``m`` the equilibrium level
    ``a / (1 - b)``, ``sigma_eq = sqrt(Var(zeta) / (1 - b^2))`` and ``score = (X_last - m) /
    sigma_eq``.  ``tradable`` is true when ``kappa >= kappa_min`` (the paper keeps stocks whose
    mean-reversion time ``1 / kappa`` is below 30 trading days, ``kappa > 252 / 30 = 8.4``).
    """

    score: float
    kappa: float
    m: float
    sigma_eq: float
    a: float
    b: float
    tradable: bool


def ou_sscore(
    cumulative_residual: Sequence[float],
    *,
    trading_days: int = 252,
    kappa_min: float | None = None,
    m_center: float = 0.0,
) -> SScore:
    """s-score of a cumulative residual series ``X`` (Avellaneda & Lee 2010, Appendix A).

    Fits ``X_{k+1} = a + b X_k + zeta`` by OLS (needs ``0 < b < 1``, else ``ValueError``),
    ``kappa = -ln(b) trading_days``, ``m = a / (1 - b) - m_center`` and returns ``s = (X_last
    - m) / sigma_eq``.  ``m_center`` is the cross-sectional mean of ``a / (1 - b)`` over the
    universe that the paper subtracts to remove a common bias (0 for a single asset).
    ``kappa_min`` defaults to ``trading_days / 30``.  Uses only the supplied window.
    """
    x = finite_series(cumulative_residual, "cumulative_residual", minimum=8)
    int_at_least(trading_days, "trading_days", 1)
    _finite(m_center, "m_center")
    kmin = trading_days / 30.0 if kappa_min is None else _finite(kappa_min, "kappa_min")
    prev, nxt = x[:-1], x[1:]
    n = len(prev)
    mean_p, mean_n = sum(prev) / n, sum(nxt) / n
    sxx = sum((p - mean_p) ** 2 for p in prev)
    if sxx <= 0.0:
        raise ValueError("cumulative_residual is constant")
    b = sum((p - mean_p) * (q - mean_n) for p, q in zip(prev, nxt, strict=True)) / sxx
    a = mean_n - b * mean_p
    if not 0.0 < b < 1.0:
        raise ValueError(f"AR(1) coefficient {b:.6g} is outside (0, 1): no mean reversion")
    resid = [q - a - b * p for p, q in zip(prev, nxt, strict=True)]
    var_zeta = sum(r * r for r in resid) / n
    sigma_eq = math.sqrt(var_zeta / (1.0 - b * b))
    m = a / (1.0 - b) - m_center
    kappa = -math.log(b) * trading_days
    return SScore((x[-1] - m) / sigma_eq, kappa, m, sigma_eq, a, b, kappa >= kmin)


def factor_residual_sscores(
    returns: Sequence[float],
    factor_returns: Sequence[Sequence[float]],
    *,
    window: int = 60,
    trading_days: int = 252,
    kappa_min: float | None = None,
    drift_adjust: bool = False,
) -> list[float | None]:
    """Rolling causal s-scores of one asset's returns against factor returns.

    ``returns`` are per-period (daily) returns, ``factor_returns`` a list of factor series of the
    same length (ETF or PCA factor returns).  At each date ``t >= window`` the last ``window``
    observations (ending at ``t`` inclusive) are regressed ``R = beta0 + beta . F + eps``, the
    residuals are cumulated into ``X`` and :func:`ou_sscore` gives the score.  Entries are
    ``None`` before the first full window, where the fit fails (``b`` outside ``(0, 1)``), or
    when ``kappa < kappa_min``.  ``drift_adjust`` applies the paper's modified score
    ``s - alpha / (kappa sigma_eq)`` with ``alpha = beta0 * trading_days`` annualised.  Each
    value uses data up to and including date ``t`` only.
    """
    r = finite_series(returns, "returns")
    cols = [finite_series(c, f"factor_returns[{i}]") for i, c in enumerate(factor_returns)]
    if not cols:
        raise ValueError("factor_returns must contain at least one factor")
    if any(len(c) != len(r) for c in cols):
        raise ValueError("returns and every factor series must have equal length")
    int_at_least(window, "window", 10)
    if window <= len(cols) + 3:
        raise ValueError("window is too short for the number of factors")
    out: list[float | None] = [None] * len(r)
    for end in range(window, len(r) + 1):
        lo = end - window
        rows = [[1.0, *(c[t] for c in cols)] for t in range(lo, end)]
        try:
            coef = lstsq(rows, r[lo:end])
            resid = [
                r[lo + i] - sum(c * v for c, v in zip(coef, rows[i], strict=True))
                for i in range(window)
            ]
            cumulative = []
            total = 0.0
            for e in resid:
                total += e
                cumulative.append(total)
            fit = ou_sscore(cumulative, trading_days=trading_days, kappa_min=kappa_min)
        except (ValueError, ArithmeticError):
            continue
        if not fit.tradable:
            continue
        score = fit.score
        if drift_adjust:
            score -= coef[0] * trading_days / (fit.kappa * fit.sigma_eq)
        out[end - 1] = score
    return out


@dataclass(frozen=True, slots=True)
class SScoreRules:
    """Avellaneda–Lee (2010) thresholds: open at ``|s| > 1.25``, close shorts below ``0.75``
    and longs above ``-0.50`` (``buy_open``, ``sell_open``, ``close_short``, ``close_long``)."""

    buy_open: float = 1.25
    sell_open: float = 1.25
    close_short: float = 0.75
    close_long: float = 0.50


def sscore_positions(scores: Sequence[float | None], rules: SScoreRules | None = None) -> list[int]:
    """Position (+1 long, -1 short, 0 flat) held after each date, from s-scores (causal).

    Rules (Avellaneda & Lee 2010, Section 4): buy to open if ``s < -buy_open``; sell to open if
    ``s > sell_open``; close a short if ``s < close_short``; close a long if ``s > -close_long``.
    A ``None`` score (no valid fit) keeps the current position and opens no new one.  The
    position at index ``t`` depends on scores up to ``t`` only; trade on the next bar to avoid
    executing at the price that produced the signal.
    """
    rule = SScoreRules() if rules is None else rules
    for name in ("buy_open", "sell_open", "close_short", "close_long"):
        _finite(getattr(rule, name), name)
    if rule.close_short >= rule.sell_open or rule.close_long >= rule.buy_open:
        raise ValueError("close thresholds must be inside the opening thresholds")
    position = 0
    out = []
    for s in scores:
        if s is not None:
            if position == 0:
                if s < -rule.buy_open:
                    position = 1
                elif s > rule.sell_open:
                    position = -1
            elif position == 1 and s > -rule.close_long:
                position = 0
            elif position == -1 and s < rule.close_short:
                position = 0
        out.append(position)
    return out
