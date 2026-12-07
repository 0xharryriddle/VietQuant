"""Optimal execution: Almgren-Chriss, Obizhaeva-Wang, Gatheral-Schied-Slynko, Cartea-Jaimungal.

All models liquidate (or acquire) a position ``X`` over ``[0, T]``.  Sizes are in shares, prices
in price units (VND for Vietnamese equities), times in any consistent unit; each function states
its units.  Nothing here looks ahead: every schedule is a deterministic function of the model
parameters, and the feedback controls of Cartea-Jaimungal use only ``(t, q, E_t[flow])``.

**Almgren-Chriss (discrete, exact).**  Almgren and Chriss, "Optimal execution of portfolio
transactions", *Journal of Risk* 3(2), 2000, DOI 10.21314/JOR.2001.041.  With ``N`` periods of
length ``tau = T/N``, permanent impact ``gamma`` (price per share), temporary impact ``eta``
(price per share per unit trading rate), half-spread ``epsilon`` and ``eta~ = eta - gamma tau/2``::

    E   = gamma X^2 / 2 + epsilon sum|n_k| + (eta~ / tau) sum n_k^2
    V   = sigma^2 tau sum_{k=1}^{N} x_k^2
    x_j = X sinh(kappa (T - t_j)) / sinh(kappa T)
    cosh(kappa tau) = 1 + lambda sigma^2 tau^2 / (2 eta~)

:func:`almgren_chriss` returns the optimal holdings, trade list, ``E`` and ``V``;
:func:`ac_efficient_frontier` traces ``(V, E)`` over risk aversions.  ``lambda = 0`` is TWAP.  The
paper's example (``S0 = 50``, ``X = 1e6``, ``T = 5`` days, ``N = 5``, ``sigma = 0.95``
$/share/day^{1/2} = 50 * 0.3 / sqrt(250), eta = 2.5e-6, gamma = 2.5e-7, epsilon = 1/16``)
is reproduced in the tests.  Continuous-time limit: ``vietquant.rl.analytic.ac_continuous``.

**Obizhaeva-Wang (2013).**  "Optimal trading strategy and supply/demand dynamics", *Journal of
Financial Markets* 16(1), 1-32, DOI 10.1016/j.finmar.2012.09.001.  Block order book of depth
``q`` (price impact ``1/q`` per share) with exponentially resilient displacement ``D`` (rate
``rho``): a trade ``x`` costs ``x (s/2 + D + x/(2q))`` and then ``D += x/q``; ``D`` decays like
``exp(-rho dt)``.  The optimal schedule is a block ``X/(rho T + 2)`` at ``0`` and at ``T`` and the
constant rate ``rho X / (rho T + 2)`` in between, with cost ``X^2 / (q (rho T + 2)) + (s/2) X``
(:func:`ow_optimal_schedule`, :func:`ow_cost`); :func:`ow_discrete_schedule` is the equally spaced
discrete-time analogue.

**Gatheral-Schied-Slynko (2012).**  "Transient linear price impact and Fredholm integral
equations", *Mathematical Finance* 22(3), 445-474, DOI 10.1111/j.1467-9965.2011.00478.x.  For a
decay kernel ``G`` the expected cost of trades ``x_i`` at times ``t_i`` is
``C(x) = (1/2) sum_ij x_i x_j G(|t_i - t_j|)``; with ``sum x_i = X`` the minimiser solves the KKT
linear system (:func:`gss_optimal_strategy`).  A unique minimiser exists iff the kernel matrix is
positive definite on ``{sum x = 0}`` (checked); convex decreasing kernels satisfy this.  The
exponential kernel reproduces the Obizhaeva-Wang discrete optimum.

**Cartea-Jaimungal.**  Cartea, Jaimungal and Penalva, *Algorithmic and High-Frequency Trading*,
CUP 2015, ch. 6, and Cartea and Jaimungal, "Incorporating order-flow into optimal execution",
*Mathematics and Financial Economics* 10, 339-364, 2016, DOI 10.1007/s11579-016-0162-z.
Selling at speed ``nu`` (shares per time) with temporary impact ``k nu^2``, permanent impact
``b`` (own and market flow), running penalty ``phi q^2`` and terminal penalty ``alpha q_T^2``::

    gamma = sqrt(phi/k),  a = alpha - b/2,  tau = T - t
    chi(t) = -sqrt(k phi) (1 + rho e^{-2 gamma tau}) / (1 - rho e^{-2 gamma tau})
    rho = (a - sqrt(k phi)) / (a + sqrt(k phi)) = 1/zeta
    q(t) = Q e^{-gamma t} (1 - rho e^{-2 gamma tau}) / (1 - rho e^{-2 gamma T})
    nu*(t, q, mu) = -(chi(t) q + h1(t)/2) / k,   h1(t) = b int_t^T [w(u)/w(t)] E_t[mu_u] du

``mu`` is the market's net buy order-flow rate; with no flow the strategy is the sinh path for
``alpha = inf`` (``rho = 1``).  The permanent impact changes the schedule only through
``a = alpha - b/2``.  ``h`` solves the HJB of :mod:`vietquant.optimal.hjb`.

**Vietnam rounding.**  :func:`round_schedule_to_lots` and :func:`round_schedule_vn` turn a
fractional schedule into HOSE-valid child orders: lots of 100 shares (odd lots are traded
separately and returned apart), limit prices clipped into the daily band (+-7 % of the reference
price, rounded inward) and snapped to the tick ladder, via :func:`vietquant.markets.get_market`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from decimal import Decimal

from vietquant.numerics import LinAlgError, cholesky, quad, solve
from vietquant.optimal.almgren_chriss import ac_cost_variance, ac_trajectory

__all__ = [
    "ACSolution",
    "CarteaJaimungalLiquidation",
    "CJPath",
    "GSSSolution",
    "OWSchedule",
    "RoundedSchedule",
    "ac_efficient_frontier",
    "almgren_chriss",
    "exponential_kernel",
    "gss_optimal_strategy",
    "kernel_is_positive_definite",
    "linear_kernel",
    "ou_expected_flow",
    "ow_cost",
    "ow_discrete_cost",
    "ow_discrete_schedule",
    "ow_optimal_cost",
    "ow_optimal_schedule",
    "power_law_kernel",
    "round_schedule_to_lots",
    "round_schedule_vn",
]


# ------------------------------------------------------------------------------ validation
def _num(name: str, value: object, low: float = -math.inf, *, open_low: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    out = float(value)
    if not math.isfinite(out) or out < low or (open_low and out <= low):
        bound = f"> {low:g}" if open_low else f">= {low:g}"
        raise ValueError(f"{name} must be a finite number {bound}")
    return out


def _count(name: str, value: object, low: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < low:
        raise ValueError(f"{name} must be an integer >= {low}")
    return value


# ------------------------------------------------------------------------- Almgren-Chriss
@dataclass(frozen=True, slots=True)
class ACSolution:
    """Optimal discrete Almgren-Chriss schedule.

    ``holdings`` is ``x_0 = X, ..., x_N = 0``; ``trades[k-1] = x_{k-1} - x_k`` (shares sold in
    period ``k``).  ``expected_cost`` is in price * shares, ``variance`` in (price * shares)^2,
    ``kappa`` the exact discrete decay rate (``0`` for TWAP), ``kappa_tilde =
    sqrt(lambda sigma^2 / eta~)`` the continuous-time approximation of it.
    """

    holdings: list[float]
    trades: list[float]
    expected_cost: float
    variance: float
    kappa: float
    kappa_tilde: float
    eta_tilde: float
    risk_aversion: float
    tau: float

    @property
    def utility(self) -> float:
        """``E + lambda V``, the quantity the schedule minimises."""
        return self.expected_cost + self.risk_aversion * self.variance


def almgren_chriss(
    shares: float,
    steps: int,
    horizon: float,
    sigma: float,
    eta: float,
    gamma: float,
    risk_aversion: float,
    epsilon: float = 0.0,
) -> ACSolution:
    """Exact discrete Almgren-Chriss (2000) optimum minimising ``E + lambda V``.

    Units: ``shares`` in shares, ``horizon`` in days (any unit), ``sigma`` in price per
    sqrt(time), ``eta`` in price/share per (share/time), ``gamma`` in price per share,
    ``epsilon`` price per share, ``risk_aversion`` in 1/price.  Requires ``eta > gamma tau / 2``.
    ``risk_aversion = 0`` is TWAP.  Deterministic; no look-ahead.
    """
    x = _num("shares", shares, 0.0, open_low=True)
    n = _count("steps", steps, 1)
    big_t = _num("horizon", horizon, 0.0, open_low=True)
    sig = _num("sigma", sigma, 0.0)
    eta_ = _num("eta", eta, 0.0, open_low=True)
    gam = _num("gamma", gamma, 0.0)
    lam = _num("risk_aversion", risk_aversion, 0.0)
    eps = _num("epsilon", epsilon, 0.0)
    tau = big_t / n
    eta_tilde = eta_ - 0.5 * gam * tau
    if eta_tilde <= 0.0:
        raise ValueError("eta must exceed gamma * tau / 2 (Almgren-Chriss eta~ > 0)")
    lam_q = lam * sig * sig
    kappa = math.acosh(1.0 + 0.5 * lam_q * tau * tau / eta_tilde) / tau if lam_q > 0.0 else 0.0
    holdings = ac_trajectory(x, n, big_t, sig, eta_, gam, lam)
    trades = [holdings[j - 1] - holdings[j] for j in range(1, n + 1)]
    e, v = ac_cost_variance(holdings, big_t, sig, eta_, gam, eps)
    return ACSolution(
        holdings=holdings,
        trades=trades,
        expected_cost=e,
        variance=v,
        kappa=kappa,
        kappa_tilde=math.sqrt(lam_q / eta_tilde),
        eta_tilde=eta_tilde,
        risk_aversion=lam,
        tau=tau,
    )


def ac_efficient_frontier(
    shares: float,
    steps: int,
    horizon: float,
    sigma: float,
    eta: float,
    gamma: float,
    risk_aversions: Sequence[float],
    epsilon: float = 0.0,
) -> list[ACSolution]:
    """Optimal schedules for each risk aversion: the efficient ``(V, E)`` frontier.

    Expected cost falls and variance rises as ``risk_aversion`` falls; no schedule has lower
    ``E`` at the same ``V``.  Returned in the order of ``risk_aversions``.
    """
    if not risk_aversions:
        raise ValueError("risk_aversions must not be empty")
    return [
        almgren_chriss(shares, steps, horizon, sigma, eta, gamma, lam, epsilon)
        for lam in risk_aversions
    ]


# ------------------------------------------------------------------------ Obizhaeva-Wang
@dataclass(frozen=True, slots=True)
class OWSchedule:
    """Block-continuous-block schedule on ``[0, horizon]``.

    ``initial_block`` is traded at ``0``, ``rate`` shares per time during ``(0, horizon)`` and
    ``final_block`` at ``horizon``.  ``rho`` is the resilience rate (1/time).
    """

    initial_block: float
    rate: float
    final_block: float
    horizon: float
    rho: float

    @property
    def total(self) -> float:
        return self.initial_block + self.rate * self.horizon + self.final_block


def ow_optimal_schedule(shares: float, horizon: float, rho: float) -> OWSchedule:
    """Obizhaeva-Wang (2013) optimum: blocks ``X/(rho T + 2)``, rate ``rho X/(rho T + 2)``.

    ``shares`` in shares (positive, one direction), ``horizon`` in time units, ``rho`` in
    1/time.  The schedule does not depend on the depth ``q``.  ``horizon -> 0`` gives two blocks
    of ``X/2`` at the same instant (one block); ``rho -> inf`` gives pure continuous trading.
    """
    x = _num("shares", shares, 0.0, open_low=True)
    big_t = _num("horizon", horizon, 0.0)
    r = _num("rho", rho, 0.0, open_low=True)
    a = r * big_t + 2.0
    return OWSchedule(x / a, r * x / a, x / a, big_t, r)


def ow_cost(schedule: OWSchedule, depth: float, half_spread: float = 0.0) -> float:
    """Exact expected cost of an :class:`OWSchedule` relative to the undisturbed price.

    ``depth`` is the book depth ``q`` in shares per unit price (impact ``1/q`` per share),
    ``half_spread`` is ``s/2`` in price.  Cost ``= sum x (s/2 + D + x/(2 q))`` over blocks plus
    ``int rate * D dt`` for the continuous part, evaluated in closed form.
    """
    q = _num("depth", depth, 0.0, open_low=True)
    hs = _num("half_spread", half_spread, 0.0)
    x0, r, xt, big_t, rho = (
        schedule.initial_block,
        schedule.rate,
        schedule.final_block,
        schedule.horizon,
        schedule.rho,
    )
    if min(x0, r, xt) < 0.0 or big_t < 0.0 or rho <= 0.0:
        raise ValueError("schedule needs nonnegative sizes, horizon >= 0 and rho > 0")
    e = math.exp(-rho * big_t)
    phi = -math.expm1(-rho * big_t) / rho  # int_0^T e^{-rho s} ds
    d0 = x0 / q
    cost = x0 * x0 / (2.0 * q) + r * (d0 * phi + (r / (q * rho)) * (big_t - phi))
    d_end = d0 * e + r * phi / q
    cost += xt * (d_end + xt / (2.0 * q))
    return cost + hs * schedule.total


def ow_optimal_cost(
    shares: float, horizon: float, rho: float, depth: float, half_spread: float = 0.0
) -> float:
    """Closed form ``X^2 / (q (rho T + 2)) + (s/2) X`` of the optimal Obizhaeva-Wang cost."""
    x = _num("shares", shares, 0.0, open_low=True)
    big_t = _num("horizon", horizon, 0.0)
    r = _num("rho", rho, 0.0, open_low=True)
    q = _num("depth", depth, 0.0, open_low=True)
    hs = _num("half_spread", half_spread, 0.0)
    return x * x / (q * (r * big_t + 2.0)) + hs * x


def ow_discrete_schedule(shares: float, periods: int, horizon: float, rho: float) -> list[float]:
    """Optimal trades at the ``periods + 1`` equally spaced times ``0, tau, ..., T``.

    ``x_0 = x_N = X / (2 + (N-1)(1 - e^{-rho tau}))`` and ``x_i = (1 - e^{-rho tau}) x_0`` in
    between (Obizhaeva and Wang 2013, discrete-time case), ``tau = horizon / periods``.
    ``periods = 1`` gives two equal blocks.
    """
    x = _num("shares", shares, 0.0, open_low=True)
    n = _count("periods", periods, 1)
    big_t = _num("horizon", horizon, 0.0)
    r = _num("rho", rho, 0.0, open_low=True)
    decay = -math.expm1(-r * big_t / n)
    x0 = x / (2.0 + (n - 1) * decay)
    return [x0] + [decay * x0] * (n - 1) + [x0]


def ow_discrete_cost(
    trades: Sequence[float],
    times: Sequence[float],
    rho: float,
    depth: float,
    half_spread: float = 0.0,
) -> float:
    """Expected cost of arbitrary trades at increasing ``times`` (O(n) recursion on ``D``)."""
    if len(trades) != len(times) or not trades:
        raise ValueError("trades and times must be non-empty and of equal length")
    r = _num("rho", rho, 0.0, open_low=True)
    q = _num("depth", depth, 0.0, open_low=True)
    hs = _num("half_spread", half_spread, 0.0)
    cost, disp, prev = 0.0, 0.0, times[0]
    for x, t in zip(trades, times, strict=True):
        if t < prev:
            raise ValueError("times must be non-decreasing")
        disp *= math.exp(-r * (t - prev))
        cost += x * (disp + x / (2.0 * q)) + hs * abs(x)
        disp += x / q
        prev = t
    return cost


# ------------------------------------------------------------ Gatheral-Schied-Slynko
Kernel = Callable[[float], float]


def exponential_kernel(g0: float, rho: float) -> Kernel:
    """``G(t) = g0 exp(-rho t)`` (Obizhaeva-Wang; ``g0 = 1/q``)."""
    g0 = _num("g0", g0, 0.0, open_low=True)
    rho = _num("rho", rho, 0.0)
    return lambda t: g0 * math.exp(-rho * t)


def power_law_kernel(g0: float, beta: float, t0: float = 1.0) -> Kernel:
    """``G(t) = g0 (1 + t/t0)^(-beta)``: convex, decreasing, positive definite."""
    g0 = _num("g0", g0, 0.0, open_low=True)
    beta = _num("beta", beta, 0.0, open_low=True)
    t0 = _num("t0", t0, 0.0, open_low=True)
    return lambda t: g0 * (1.0 + t / t0) ** (-beta)


def linear_kernel(g0: float, t_max: float) -> Kernel:
    """``G(t) = g0 max(1 - t/t_max, 0)``: linear decay to zero at ``t_max``."""
    g0 = _num("g0", g0, 0.0, open_low=True)
    t_max = _num("t_max", t_max, 0.0, open_low=True)
    return lambda t: g0 * max(1.0 - t / t_max, 0.0)


def _kernel_matrix(times: Sequence[float], kernel: Kernel) -> list[list[float]]:
    n = len(times)
    if n < 1:
        raise ValueError("times must not be empty")
    if any(b < a for a, b in zip(times, times[1:], strict=False)):
        raise ValueError("times must be non-decreasing")
    m = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            g = float(kernel(abs(times[i] - times[j])))
            if not math.isfinite(g):
                raise ValueError("kernel returned a non-finite value")
            m[i][j] = m[j][i] = g
    return m


def _convex_on_constraint(m: list[list[float]]) -> bool:
    """Positive definiteness of ``m`` on ``{sum x = 0}`` (basis ``e_i - e_{i+1}``)."""
    n = len(m)
    if n == 1:
        return m[0][0] > 0.0  # one trade: cost G(0) X^2 / 2 must be positive
    r = [
        [m[i][j] - m[i + 1][j] - m[i][j + 1] + m[i + 1][j + 1] for j in range(n - 1)]
        for i in range(n - 1)
    ]
    try:
        cholesky(r)
    except LinAlgError:
        return False
    return True


def kernel_is_positive_definite(times: Sequence[float], kernel: Kernel) -> bool:
    """Whether the cost form is strictly convex on the constraint ``sum x = 0`` (Cholesky)."""
    return _convex_on_constraint(_kernel_matrix(times, kernel))


@dataclass(frozen=True, slots=True)
class GSSSolution:
    """Minimiser of ``(1/2) x' G x`` subject to ``sum x = X``: ``trades`` and ``cost``."""

    times: list[float]
    trades: list[float]
    cost: float
    multiplier: float


def gss_optimal_strategy(times: Sequence[float], kernel: Kernel, shares: float) -> GSSSolution:
    """Optimal discrete strategy for the transient-impact cost with decay kernel ``G``.

    Trades ``x_i`` at ``times`` (non-decreasing) cost ``(1/2) sum_ij x_i x_j G(|t_i - t_j|)``;
    ``kernel`` is in price per share (``G(0)`` is the instantaneous impact).  Solves the KKT
    system ``G x = lambda 1, 1'x = X``.  Raises ``ValueError`` unless the matrix is positive
    definite on ``{sum x = 0}`` (then the minimiser exists and is unique).  Trades may be
    negative (round trips) for kernels that are not convex.
    """
    big_x = _num("shares", shares)
    ts = [_num("time", t, 0.0) for t in times]
    m = _kernel_matrix(ts, kernel)
    if not _convex_on_constraint(m):
        raise ValueError(
            "kernel matrix is not positive definite on {sum x = 0}: "
            "no unique optimal strategy (non-convex decay kernel?)"
        )
    n = len(ts)
    kkt = [row + [-1.0] for row in m] + [[1.0] * n + [0.0]]
    try:
        sol = solve(kkt, [0.0] * n + [big_x])
    except LinAlgError as exc:
        raise ValueError(f"KKT system is singular: {exc}") from exc
    x, lam = sol[:n], sol[n]
    cost = 0.5 * math.fsum(x[i] * m[i][j] * x[j] for i in range(n) for j in range(n))
    return GSSSolution(ts, x, cost, lam)


# ----------------------------------------------------------------- Cartea-Jaimungal
ExpectedFlow = Callable[[float], float]


def ou_expected_flow(mu_t: float, t: float, theta: float, kappa: float) -> ExpectedFlow:
    """``u -> E_t[mu_u] = theta + (mu_t - theta) exp(-kappa (u - t))`` for OU order flow."""
    mu_t = _num("mu_t", mu_t)
    t = _num("t", t)
    theta = _num("theta", theta)
    kappa = _num("kappa", kappa, 0.0)
    return lambda u: theta + (mu_t - theta) * math.exp(-kappa * (u - t))


@dataclass(frozen=True, slots=True)
class CJPath:
    """Discretised optimal liquidation: ``inventory[j]`` at ``times[j]``, ``speed[j]`` the
    shares/time sold on ``[times[j], times[j+1])`` and ``trades[j] = speed[j] * dt``."""

    times: list[float]
    inventory: list[float]
    speed: list[float]
    trades: list[float]


@dataclass(frozen=True, slots=True)
class CarteaJaimungalLiquidation:
    """Cartea-Jaimungal liquidation problem on ``[0, horizon]``.

    ``k`` temporary impact (cost ``k nu^2`` per time: price*shares/(shares/time)... i.e. price
    per share per (share/time)), ``b`` permanent impact (price per share), ``phi`` running
    inventory penalty (price per share^2 per time) and ``alpha`` terminal penalty (price per
    share^2, ``math.inf`` forces full liquidation).  Requires ``alpha >= b/2``.
    """

    k: float
    phi: float
    alpha: float
    horizon: float
    b: float = 0.0

    def __post_init__(self) -> None:
        _num("k", self.k, 0.0, open_low=True)
        _num("phi", self.phi, 0.0)
        _num("b", self.b, 0.0)
        _num("horizon", self.horizon, 0.0, open_low=True)
        if isinstance(self.alpha, bool) or not isinstance(self.alpha, (int, float)):
            raise ValueError("alpha must be a number >= b/2 (or math.inf)")
        if math.isnan(self.alpha) or self.alpha < 0.5 * self.b:
            raise ValueError("alpha must be >= b/2 for a convex problem (or math.inf)")

    # --- constants -------------------------------------------------------------------
    @property
    def gamma(self) -> float:
        """``sqrt(phi / k)``, the inventory decay rate."""
        return math.sqrt(self.phi / self.k)

    @property
    def _a(self) -> float:
        return self.alpha - 0.5 * self.b

    @property
    def rho(self) -> float:
        """``(a - sqrt(k phi)) / (a + sqrt(k phi))``, ``a = alpha - b/2``; ``1/zeta``.

        ``alpha = inf`` gives ``1`` (``zeta = 1``: the sinh path).  ``phi = 0`` gives ``1``
        (a degenerate case treated separately).
        """
        s = math.sqrt(self.k * self.phi)
        if math.isinf(self._a):
            return 1.0
        if self._a + s == 0.0:
            return 1.0
        return (self._a - s) / (self._a + s)

    @property
    def zeta(self) -> float:
        """The paper's ``zeta = (a + sqrt(k phi)) / (a - sqrt(k phi))`` (``inf`` if singular)."""
        r = self.rho
        return math.inf if r == 0.0 else 1.0 / r

    # --- Riccati solution ------------------------------------------------------------
    def chi(self, t: float) -> float:
        """``chi = h2 + b/2``: solves ``chi' = phi - chi^2 / k``, ``chi(T) = -(alpha - b/2)``."""
        tau = self._tau(t)
        if self.phi == 0.0:
            a = self._a
            if math.isinf(a):
                return -math.inf if tau == 0.0 else -self.k / tau
            return -self.k * a / (self.k + a * tau)
        s = math.sqrt(self.k * self.phi)
        e = math.exp(-2.0 * self.gamma * tau)
        rho = self.rho
        den = 1.0 - rho * e
        if den == 0.0:  # alpha = inf at t = T: the speed is unbounded
            return -math.inf
        return -s * (1.0 + rho * e) / den

    def _tau(self, t: float) -> float:
        t = _num("t", t)
        if t < -1e-12 or t > self.horizon + 1e-12:
            raise ValueError("t must lie in [0, horizon]")
        return max(self.horizon - t, 0.0)

    def inventory(self, t: float, q0: float) -> float:
        """Optimal inventory ``q(t)`` without order flow, starting from ``q0`` at ``t = 0``."""
        tau = self._tau(t)
        if self.phi == 0.0:
            a = self._a
            if math.isinf(a):
                return q0 * tau / self.horizon
            return q0 * (self.k + a * tau) / (self.k + a * self.horizon)
        g, rho = self.gamma, self.rho
        e_tau = math.exp(-2.0 * g * tau)
        e_big = math.exp(-2.0 * g * self.horizon)
        return q0 * math.exp(-g * (self.horizon - tau)) * (1.0 - rho * e_tau) / (1.0 - rho * e_big)

    def speed_path(self, t: float, q0: float) -> float:
        """Optimal selling speed ``nu*(t)`` along the no-flow path (shares per time)."""
        tau = self._tau(t)
        if self.phi == 0.0:
            a = self._a
            if math.isinf(a):
                return q0 / self.horizon
            return a * q0 / (self.k + a * self.horizon)
        g, rho = self.gamma, self.rho
        e_tau = math.exp(-2.0 * g * tau)
        e_big = math.exp(-2.0 * g * self.horizon)
        return (
            q0 * g * math.exp(-g * (self.horizon - tau)) * (1.0 + rho * e_tau) / (1.0 - rho * e_big)
        )

    def speed(self, t: float, q: float) -> float:
        """Feedback speed ``nu*(t, q) = -chi(t) q / k`` (no order flow).

        With ``alpha = inf`` the speed at ``t = T`` is ``+-inf`` (``0`` if ``q = 0``).
        """
        chi = self.chi(t)
        if math.isinf(chi):
            return 0.0 if q == 0.0 else math.copysign(math.inf, q)
        return -chi * q / self.k

    # --- order flow ------------------------------------------------------------------
    def _ratio(self, t: float, u: float) -> float:
        """``w(u) / w(t)``: the Feynman-Kac discount ``exp(int_t^u chi / k)``."""
        if self.phi == 0.0:
            a = self._a
            if math.isinf(a):
                return (self.horizon - u) / (self.horizon - t)
            return (self.k + a * (self.horizon - u)) / (self.k + a * (self.horizon - t))
        g, rho = self.gamma, self.rho
        e_u = math.exp(-2.0 * g * (self.horizon - u))
        e_t = math.exp(-2.0 * g * (self.horizon - t))
        return math.exp(-g * (u - t)) * (1.0 - rho * e_u) / (1.0 - rho * e_t)

    def h1(self, t: float, expected_flow: ExpectedFlow) -> float:
        """``h1(t) = b int_t^T [w(u)/w(t)] E_t[mu_u] du`` (Cartea-Jaimungal 2016, eq. 23).

        ``expected_flow(u)`` is ``E_t[mu_u]`` for ``u in [t, T]`` in shares per time; see
        :func:`ou_expected_flow`.  Zero when ``b = 0``.
        """
        self._tau(t)
        if self.b == 0.0 or t >= self.horizon:
            return 0.0
        return self.b * quad(lambda u: self._ratio(t, u) * expected_flow(u), t, self.horizon)

    def order_flow_speed(self, t: float, q: float, expected_flow: ExpectedFlow) -> float:
        """Optimal speed ``nu* = -(chi(t) q + h1(t)/2) / k`` given the expected net order flow.

        An expected net buy flow (``mu > 0``, price drifting up) slows the sale; when the
        flow is persistent enough the investor may even buy (``nu < 0``).
        """
        chi = self.chi(t)
        if math.isinf(chi):  # alpha = inf at t = T: unbounded speed, as in speed()
            return 0.0 if q == 0.0 else math.copysign(math.inf, q)
        return -(chi * q + 0.5 * self.h1(t, expected_flow)) / self.k

    def value(self, t: float, q: float, mu: float = 0.0) -> float:
        """Value ``h(t, q) = h0 + q h1 + q^2 (chi - b/2)`` for constant net flow ``mu``.

        ``h`` is the HJB value in excess of ``x + q (S - Delta/2)`` (cash plus marked
        inventory), so ``h(0, Q)`` is minus the expected cost of the optimal strategy.  Verified
        against the finite-difference solver in ``vietquant.optimal.hjb``.
        """
        mu = _num("mu", mu)
        h2 = self.chi(t) - 0.5 * self.b
        if mu == 0.0 or self.b == 0.0:
            return q * q * h2
        flow: ExpectedFlow = lambda _u: mu  # noqa: E731
        h1 = self.h1(t, flow)
        h0 = quad(lambda u: self.h1(u, flow) ** 2, t, self.horizon) / (4.0 * self.k)
        return h0 + q * h1 + q * q * h2

    def path(
        self,
        q0: float,
        steps: int,
        mu_path: Sequence[float] | None = None,
        theta: float = 0.0,
        kappa: float = 0.0,
    ) -> CJPath:
        """Simulate the feedback strategy on ``steps`` Euler steps.

        Without ``mu_path`` the no-flow exact path.  With ``mu_path`` (the realised net flow at
        each of the ``steps`` step starts, shares/time) the speed at step ``j`` is
        :meth:`order_flow_speed` with the OU forecast
        ``theta + (mu_j - theta) e^{-kappa (u - t_j)}``, so it uses only information up to ``t_j``.
        """
        n = _count("steps", steps, 1)
        dt = self.horizon / n
        times = [self.horizon * j / n for j in range(n + 1)]
        inv = [float(q0)]
        speed: list[float] = []
        trades: list[float] = []
        if mu_path is None:
            inv = [self.inventory(tj, q0) for tj in times]
            speed = [self.speed_path(tj, q0) for tj in times[:-1]]
            trades = [inv[j] - inv[j + 1] for j in range(n)]
            return CJPath(times, inv, speed, trades)
        if len(mu_path) != n:
            raise ValueError("mu_path must have one entry per step")
        for j in range(n):
            flow = ou_expected_flow(mu_path[j], times[j], theta, kappa)
            nu = self.order_flow_speed(times[j], inv[j], flow)
            speed.append(nu)
            trades.append(nu * dt)
            inv.append(inv[j] - nu * dt)
        return CJPath(times, inv, speed, trades)


# ------------------------------------------------------------------ Vietnam rounding
@dataclass(frozen=True, slots=True)
class RoundedSchedule:
    """A schedule rounded to the venue's lot size and price rules.

    ``trades`` are whole multiples of ``lot`` (shares); ``odd_lot`` is the remainder
    ``total mod lot`` to be traded separately (HOSE odd-lot board), so
    ``sum(trades) + odd_lot`` equals the (integer) total.  ``prices`` are limit prices clipped
    into ``band`` and snapped to the tick ladder (``None`` if no prices were given);
    ``clipped[i]`` says whether price ``i`` was moved by the band.  ``parents[i]`` is the index
    of the input trade that child order ``i`` came from (zero-lot children are dropped and
    children above the venue's ``max_order_quantity`` are split, so the lists can be shorter
    or longer than the input); ``prices`` and ``clipped`` are aligned with ``trades``.
    """

    trades: list[int]
    odd_lot: int
    lot: int
    prices: list[float] | None
    band: tuple[float, float] | None
    clipped: list[bool]
    parents: list[int] = field(default_factory=list)


def round_schedule_to_lots(trades: Sequence[float], lot: int = 100) -> tuple[list[int], int]:
    """Round non-negative child-order sizes to multiples of ``lot`` keeping the total.

    The total is rounded to the nearest share, split into whole lots plus an odd-lot remainder
    ``< lot``, and the whole lots are allocated by the largest-remainder method (earlier trades
    win ties), so each child order moves by less than one lot from its target.  Returns
    ``(lot_trades, odd_lot)``.  Positions are preserved, so children smaller than half a lot
    can come back as ``0`` (``[30, 40]`` gives ``([0, 0], 70)``); :func:`round_schedule_vn`
    drops them.
    """
    lot = _count("lot", lot, 1)
    if not trades:
        raise ValueError("trades must not be empty")
    sizes = [_num("trade", x, 0.0) for x in trades]
    total = round(math.fsum(sizes))
    whole = total // lot
    odd = total - whole * lot
    if whole == 0:
        return [0] * len(sizes), odd
    scale = whole * lot / math.fsum(sizes) / lot
    targets = [x * scale for x in sizes]  # in lots, sums to `whole`
    floors = [math.floor(v + 1e-12) for v in targets]
    missing = whole - sum(floors)
    order = sorted(range(len(sizes)), key=lambda i: (-(targets[i] - floors[i]), i))
    for i in order[:missing]:
        floors[i] += 1
    return [f * lot for f in floors], odd


def round_schedule_vn(
    trades: Sequence[float],
    *,
    reference_price: float | None = None,
    prices: Sequence[float] | None = None,
    side: str = "buy",
    market: str = "vn.hose",
    wide: bool = False,
) -> RoundedSchedule:
    """Round a schedule to the lot size, order cap, daily band and tick ladder of a venue.

    ``market`` is a :func:`vietquant.markets.get_market` id (default HOSE: 100-share lots,
    500,000-share order cap, +-7 % band, tick 10/50/100 VND by price).  Children rounded to zero
    lots are dropped; children above ``max_order_quantity`` are split into several orders of at
    most the cap (largest lot multiple), each inheriting the parent's price (see ``parents``).
    ``prices`` (limit prices in VND, one per input trade) need ``reference_price`` (VND): they
    are clipped into ``[floor, ceiling]`` and snapped to the tick grid conservatively (buys
    down, sells up).  ``wide=True`` uses the venue's wide band (first listing day, +-20 % on
    HOSE) where the profile has one.  Pure arithmetic; no look-ahead.
    """
    from vietquant.core.domain import Side
    from vietquant.markets import get_market

    rules = get_market(market)
    lot = int(rules.lot_size)
    if side not in ("buy", "sell"):
        raise ValueError("side must be 'buy' or 'sell'")
    if prices is not None:
        if reference_price is None:
            raise ValueError("reference_price is required to clip prices into the daily band")
        if len(prices) != len(trades):
            raise ValueError("prices must have one entry per trade")
    raw, odd = round_schedule_to_lots(trades, lot)
    cap = None
    if rules.max_order_quantity is not None:
        cap = int(rules.max_order_quantity) // lot * lot
    children: list[int] = []
    parents: list[int] = []
    for i, size in enumerate(raw):
        while size > 0:
            piece = size if cap is None else min(size, cap)
            children.append(piece)
            parents.append(i)
            size -= piece
    if prices is None:
        return RoundedSchedule(children, odd, lot, None, None, [], parents)
    ref = Decimal(repr(_num("reference_price", reference_price, 0.0, open_low=True)))
    limits = rules.limits(ref, wide=wide)
    floor, ceiling = limits if limits is not None else (Decimal(0), Decimal(10) ** 12)
    sd = Side.BUY if side == "buy" else Side.SELL
    snapped: list[tuple[float, bool]] = []
    for p in prices:
        px = Decimal(repr(_num("price", p, 0.0, open_low=True)))
        moved = px < floor or px > ceiling
        px = min(max(px, floor), ceiling)
        px = min(max(rules.ticks.round(px, sd), floor), ceiling)
        snapped.append((float(px), moved))
    out = [snapped[i][0] for i in parents]
    clipped = [snapped[i][1] for i in parents]
    return RoundedSchedule(
        children, odd, lot, out, (float(floor), float(ceiling)), clipped, parents
    )
