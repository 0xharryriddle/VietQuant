"""Almgren-Chriss optimal liquidation: sell ``X`` shares over ``N`` periods under market impact.

**Model** (Almgren & Chriss, "Optimal execution of portfolio transactions", *Journal of Risk*
3(2), 2000).  The horizon ``T`` is cut into ``N`` periods of length ``tau = T/N``.  Holdings
``x_0 = X, x_1, ..., x_N = 0`` fall by the trade ``n_k = x_{k-1} - x_k`` in period ``k``.  The
unaffected price is an arithmetic Brownian motion; trading moves it in two ways::

    S_k      = S_{k-1} + sigma sqrt(tau) xi_k - gamma n_k          (permanent impact)
    S~_k     = S_{k-1} - (epsilon sgn(n_k) + eta n_k / tau)        (execution price, temporary)

The trade ``n_k`` executes at ``S~_k`` *before* the diffusion ``xi_k`` of period ``k`` is
drawn, so the agent never trades at a price it has not seen.  The implementation shortfall is
``X S_0 - sum_k n_k S~_k``.  With ``eta~ = eta - gamma tau / 2`` its mean and variance are::

    E[shortfall] = gamma X^2 / 2 + epsilon sum|n_k| + (eta~ / tau) sum n_k^2
    Var          = sigma^2 tau sum_{k=1}^{N} x_k^2

and the mean-variance utility ``E + lambda Var`` is minimised by the *trajectory*
``x_j = X sinh(kappa (T - t_j)) / sinh(kappa T)`` with ``cosh(kappa tau) = 1 + lambda sigma^2
tau^2 / (2 eta~)`` (:func:`ac_trajectory`).  ``lambda = 0`` gives TWAP (a straight line);
large ``lambda`` front-loads the sale.  :func:`ac_frontier` traces the efficient frontier
(lowest expected cost for each variance).  With several correlated assets and diagonal impact
the same derivation decouples along the eigenvectors of ``H^{-1/2} C H^{-1/2}`` (``H`` the
diagonal impact matrix, ``C`` the covariance): :func:`ac_multi_trajectory`.  For uncorrelated
assets this is the single-asset formula per asset.

**Environment.**  ``LiquidationEnv`` plays this model.  Optional extensions are a stochastic
liquidity multiplier on ``eta`` and a stochastic volatility multiplier on ``sigma`` (mean-one
log-AR(1) processes); both are announced one period ahead in the observation (a volatility
forecast and a liquidity quote), so the observation is causal.  The closed forms and the
baselines use the *nominal* (multiplier-free) parameters; the extensions are where an adaptive
policy can beat the static AC trajectory.

* **Action.**  Fraction of the remaining inventory to sell this period, in ``[0, 1]`` per
  asset (``actions="continuous"``), or one index into ``grid`` (``actions="discrete"``, one
  asset).  The last period always sells everything left (``info["forced"]``).
* **Reward.**  Per step, in basis points of the initial notional ``sum X_i S_0i``::

      -(n_k (S_0 - S~_k) + lambda tau sigma_k^2 x_k^2) / notional * 1e4

  i.e. the realised implementation shortfall of the trade plus the mean-variance risk charge
  on the inventory left over the period (multi-asset: ``lambda tau x' C_k x``).  The
  undiscounted return is therefore ``-(shortfall + lambda * realised exposure)``, whose
  expectation is exactly the AC utility, so the AC trajectory is the optimal static policy.
* **Observation.**  ``time_left`` (``(N-k)/N``), inventory fraction and price deviation in
  units of ``sigma sqrt(T)`` per asset, ``eta_mult`` and ``sigma_mult`` (clipped to
  ``[0, 10]``).  Prices are arithmetic and may go negative for absurd parameters.
* **Info.**  Dollar components of the step shortfall (``perm_cost``, ``timing_cost``,
  ``spread_cost``, ``temp_cost`` sum to ``shortfall_step``), ``risk_penalty``, cumulative
  ``shortfall`` and ``shortfall_bps`` and ``risk_cost``, ``remaining_frac``, ``forced``.
  Summing ``perm_cost + spread_cost + temp_cost`` over an episode is deterministic given
  the trades (no liquidity noise); ``timing_cost`` carries all the price risk.

Defaults are the paper's example (``X = 1e6`` shares, ``S_0 = 50``, 30 % annual volatility,
``T = 5`` days in ``N = 10`` periods, ``lambda = 2e-6``).  ``baseline_policies(env)`` gives
``ac`` (the optimal trajectory for the env's ``risk_aversion``), ``twap`` and ``immediate``
policies for ``compare_policies``.

Config keys (``LiquidationEnv.from_config``): ``shares``, ``s0``, ``sigma``, ``gamma``,
``eta``, ``epsilon`` (each a number, or a list with one entry per asset), ``correlation``
(matrix, several assets), ``horizon``, ``steps``, ``risk_aversion``, ``liquidity_vol``,
``volatility_vol``, ``persistence``, ``actions``, ``grid``, ``seed``.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

from vietquant.rl.core import Action, Env, Info, Observation, StepResult
from vietquant.rl.spaces import Box, Discrete

_SEED_STRIDE = 1_000_003
_DEV_CLIP = 10.0
_MULT_CLIP = 10.0
_MAX_STEPS = 10_000
_MAX_ASSETS = 50
_CONFIG_KEYS = frozenset(
    {
        "shares",
        "s0",
        "sigma",
        "gamma",
        "eta",
        "epsilon",
        "correlation",
        "horizon",
        "steps",
        "risk_aversion",
        "liquidity_vol",
        "volatility_vol",
        "persistence",
        "actions",
        "grid",
        "seed",
    }
)
DEFAULT_GRID = (0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0)

Matrix = list[list[float]]


# ---------------------------------------------------------------------------- validation
def _number(
    name: str, value: object, low: float = -math.inf, high: float = math.inf, *, open_low=False
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number) or (number <= low if open_low else number < low) or number > high:
        bound = f"> {low}" if open_low else f">= {low}"
        raise ValueError(
            f"{name} must be a finite number {bound}"
            + (f" and <= {high}" if high < math.inf else "")
        )
    return number


def _integer(name: str, value: object, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    return value


def _per_asset(name: str, value: object, low: float, *, open_low: bool = False) -> list[float]:
    items = value if isinstance(value, Sequence) and not isinstance(value, str) else [value]
    if not 1 <= len(items) <= _MAX_ASSETS:
        raise ValueError(f"{name} must hold between 1 and {_MAX_ASSETS} numbers")
    return [_number(name, v, low, open_low=open_low) for v in items]


# ---------------------------------------------------------------------------- linear algebra
def _cholesky(a: Matrix) -> Matrix:
    n = len(a)
    low = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = a[i][j] - sum(low[i][k] * low[j][k] for k in range(j))
            if i == j:
                if s <= 1e-12 * max(1.0, abs(a[i][i])):
                    raise ValueError("covariance matrix must be positive definite")
                low[i][i] = math.sqrt(s)
            else:
                low[i][j] = s / low[j][j]
    return low


def eigh(matrix: Sequence[Sequence[float]]) -> tuple[list[float], Matrix]:
    """Eigenvalues and eigenvectors (columns) of a symmetric matrix by cyclic Jacobi rotations."""
    n = len(matrix)
    a = [[float(v) for v in row] for row in matrix]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    scale = sum(a[i][j] ** 2 for i in range(n) for j in range(n)) or 1.0
    for _ in range(100):
        off = sum(a[i][j] ** 2 for i in range(n) for j in range(n) if i != j)
        if off <= 1e-28 * scale:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                if a[p][q] == 0.0:
                    continue
                theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q])
                t = math.copysign(1.0, theta) / (abs(theta) + math.sqrt(theta * theta + 1.0))
                c = 1.0 / math.sqrt(t * t + 1.0)
                s = t * c
                for k in range(n):
                    akp, akq = a[k][p], a[k][q]
                    a[k][p], a[k][q] = c * akp - s * akq, s * akp + c * akq
                for k in range(n):
                    apk, aqk = a[p][k], a[q][k]
                    a[p][k], a[q][k] = c * apk - s * aqk, s * apk + c * aqk
                for k in range(n):
                    vkp, vkq = v[k][p], v[k][q]
                    v[k][p], v[k][q] = c * vkp - s * vkq, s * vkp + c * vkq
    return [a[i][i] for i in range(n)], v


# ---------------------------------------------------------------------------- closed forms
def _sinh_ratio(a: float, b: float) -> float:
    """``sinh(a) / sinh(b)`` for ``0 <= a <= b``, ``b > 0``, without overflow."""
    if a <= 0.0:
        return 0.0
    return math.exp(a - b) * (-math.expm1(-2.0 * a)) / (-math.expm1(-2.0 * b))


def _kappa(eta_tilde: float, lam_q: float, tau: float) -> float:
    """Solve ``cosh(kappa tau) = 1 + lam_q tau^2 / (2 eta_tilde)`` (``lam_q = lambda sigma^2``)."""
    if lam_q <= 0.0:
        return 0.0
    return math.acosh(1.0 + 0.5 * lam_q * tau * tau / eta_tilde) / tau


def _eta_tilde(eta: float, gamma: float, tau: float) -> float:
    out = eta - 0.5 * gamma * tau
    if out <= 0.0:
        raise ValueError("temporary impact must exceed gamma * tau / 2 (eta > gamma tau / 2)")
    return out


def ac_trajectory(
    shares: float,
    steps: int,
    horizon: float,
    sigma: float,
    eta: float,
    gamma: float,
    risk_aversion: float,
) -> list[float]:
    """Holdings ``x_0 .. x_N`` minimising ``E + lambda Var`` (Almgren & Chriss 2000, eq. 18).

    ``risk_aversion = 0`` returns the TWAP line.
    """
    tau = horizon / steps
    kappa = _kappa(_eta_tilde(eta, gamma, tau), risk_aversion * sigma * sigma, tau)
    if kappa == 0.0:
        return [shares * (steps - j) / steps for j in range(steps + 1)]
    big = kappa * horizon
    return [shares * _sinh_ratio(kappa * (steps - j) * tau, big) for j in range(steps)] + [0.0]


def ac_cost_variance(
    holdings: Sequence[float],
    horizon: float,
    sigma: float,
    eta: float,
    gamma: float,
    epsilon: float,
) -> tuple[float, float]:
    """Expected shortfall and its variance of a liquidation schedule (any ``x_0 .. x_N``)."""
    steps = len(holdings) - 1
    tau = horizon / steps
    trades = [holdings[k - 1] - holdings[k] for k in range(1, steps + 1)]
    expected = (
        0.5 * gamma * holdings[0] ** 2
        + epsilon * sum(abs(n) for n in trades)
        + (eta - 0.5 * gamma * tau) / tau * sum(n * n for n in trades)
    )
    variance = sigma * sigma * tau * sum(x * x for x in holdings[1:])
    return expected, variance


def ac_frontier(
    shares: float,
    steps: int,
    horizon: float,
    sigma: float,
    eta: float,
    gamma: float,
    epsilon: float,
    risk_aversions: Sequence[float],
) -> list[dict[str, float]]:
    """The efficient frontier: for each ``lambda`` the optimal schedule's ``(E, Var)``.

    Rows hold ``risk_aversion``, ``expected_cost`` and ``variance``.  Expected cost rises and
    variance falls as ``lambda`` grows; no schedule has lower expected cost at equal variance.
    """
    rows = []
    for lam in risk_aversions:
        x = ac_trajectory(shares, steps, horizon, sigma, eta, gamma, lam)
        e, v = ac_cost_variance(x, horizon, sigma, eta, gamma, epsilon)
        rows.append({"risk_aversion": float(lam), "expected_cost": e, "variance": v})
    return rows


def ac_multi_trajectory(
    shares: Sequence[float],
    steps: int,
    horizon: float,
    covariance: Sequence[Sequence[float]],
    eta: Sequence[float],
    gamma: Sequence[float],
    risk_aversion: float,
) -> list[list[float]]:
    """Optimal holdings ``x_0 .. x_N`` (each a list per asset) for correlated assets.

    Stationarity gives ``x_{k+1} - 2 x_k + x_{k-1} = tau^2 lambda H^{-1} C x_k`` with
    ``H = diag(eta - gamma tau / 2)``.  In ``y = H^{1/2} x`` and the eigenbasis ``U`` of
    ``Q = H^{-1/2} C H^{-1/2}`` the modes decouple, each solved by the single-asset formula
    with ``sigma^2 -> q_m``.  Assumes the solution stays between 0 and ``X`` (true when the
    assets are not strongly negatively correlated); the expected-cost formula
    :func:`ac_multi_cost_variance` is exact only for monotone schedules.
    """
    m = len(shares)
    tau = horizon / steps
    h = [_eta_tilde(eta[i], gamma[i], tau) for i in range(m)]
    q = [[covariance[i][j] / math.sqrt(h[i] * h[j]) for j in range(m)] for i in range(m)]
    values, u = eigh(q)
    y0 = [math.sqrt(h[i]) * shares[i] for i in range(m)]
    z0 = [sum(u[i][mode] * y0[i] for i in range(m)) for mode in range(m)]
    kappas = [_kappa(1.0, risk_aversion * max(values[mode], 0.0), tau) for mode in range(m)]
    # Q is already divided by H, so _kappa gets eta_tilde = 1: cosh(k tau) = 1 + lam q tau^2 / 2
    path: list[list[float]] = []
    for j in range(steps + 1):
        if j == steps:
            path.append([0.0] * m)
            continue
        z = [
            z0[mode] * (steps - j) / steps
            if kappas[mode] == 0.0
            else z0[mode] * _sinh_ratio(kappas[mode] * (steps - j) * tau, kappas[mode] * horizon)
            for mode in range(m)
        ]
        path.append(
            [sum(u[i][mode] * z[mode] for mode in range(m)) / math.sqrt(h[i]) for i in range(m)]
        )
    return path


def ac_multi_cost_variance(
    holdings: Sequence[Sequence[float]],
    horizon: float,
    covariance: Sequence[Sequence[float]],
    eta: Sequence[float],
    gamma: Sequence[float],
    epsilon: Sequence[float],
) -> tuple[float, float]:
    """Expected shortfall and variance of a multi-asset schedule (diagonal impact)."""
    steps = len(holdings) - 1
    m = len(holdings[0])
    tau = horizon / steps
    expected = 0.0
    for i in range(m):
        expected += 0.5 * gamma[i] * holdings[0][i] ** 2
        for k in range(1, steps + 1):
            n = holdings[k - 1][i] - holdings[k][i]
            expected += epsilon[i] * abs(n) + (eta[i] - 0.5 * gamma[i] * tau) / tau * n * n
    variance = 0.0
    for k in range(1, steps + 1):
        x = holdings[k]
        variance += tau * sum(covariance[i][j] * x[i] * x[j] for i in range(m) for j in range(m))
    return expected, variance


# ---------------------------------------------------------------------------- environment
class LiquidationEnv(Env):
    """Sell ``shares`` over ``steps`` periods with linear market impact; see the module doc."""

    id: ClassVar[str] = "vietquant/Liquidation-v0"

    def __init__(
        self,
        *,
        shares: float | Sequence[float] = 1_000_000.0,
        s0: float | Sequence[float] = 50.0,
        sigma: float | Sequence[float] = 0.95,
        gamma: float | Sequence[float] = 2.5e-7,
        eta: float | Sequence[float] = 2.5e-6,
        epsilon: float | Sequence[float] = 0.0625,
        correlation: Sequence[Sequence[float]] | None = None,
        horizon: float = 5.0,
        steps: int = 10,
        risk_aversion: float = 2e-6,
        liquidity_vol: float = 0.0,
        volatility_vol: float = 0.0,
        persistence: float = 0.9,
        actions: str = "continuous",
        grid: Sequence[float] = DEFAULT_GRID,
        seed: int = 0,
    ) -> None:
        self.shares = _per_asset("shares", shares, 0.0, open_low=True)
        self.n_assets = m = len(self.shares)
        self.s0 = self._broadcast("s0", s0, 0.0, m, open_low=True)
        self.sigma = self._broadcast("sigma", sigma, 0.0, m)
        self.gamma = self._broadcast("gamma", gamma, 0.0, m)
        self.eta = self._broadcast("eta", eta, 0.0, m, open_low=True)
        self.epsilon = self._broadcast("epsilon", epsilon, 0.0, m)
        self.horizon = _number("horizon", horizon, 0.0, open_low=True)
        self.steps = _integer("steps", steps, 1, _MAX_STEPS)
        self.tau = self.horizon / self.steps
        for i in range(m):
            _eta_tilde(self.eta[i], self.gamma[i], self.tau)
        self.risk_aversion = _number("risk_aversion", risk_aversion, 0.0)
        self.liquidity_vol = _number("liquidity_vol", liquidity_vol, 0.0, 5.0)
        self.volatility_vol = _number("volatility_vol", volatility_vol, 0.0, 5.0)
        self.persistence = _number("persistence", persistence, 0.0, 1.0)
        if self.persistence >= 1.0:
            raise ValueError("persistence must be < 1")
        self.seed = _integer("seed", seed, 0, 2**62)
        corr = self._correlation(correlation, m)
        self.covariance: Matrix = [
            [self.sigma[i] * self.sigma[j] * corr[i][j] for j in range(m)] for i in range(m)
        ]
        self._chol = _cholesky(corr)
        self.notional = sum(x * p for x, p in zip(self.shares, self.s0, strict=True))
        if actions not in ("continuous", "discrete"):
            raise ValueError("actions must be 'continuous' or 'discrete'")
        self.actions = actions
        names_obs = ["time_left"]
        suffix = [""] if m == 1 else [f"_{i}" for i in range(m)]
        names_obs += [f"inventory{s}" for s in suffix] + [f"price_dev{s}" for s in suffix]
        names_obs += ["eta_mult", "sigma_mult"]
        self.observation_names = tuple(names_obs)
        low = [0.0] + [0.0] * m + [-_DEV_CLIP] * m + [0.0, 0.0]
        high = [1.0] + [1.0] * m + [_DEV_CLIP] * m + [_MULT_CLIP, _MULT_CLIP]
        self.observation_space = Box(tuple(low), tuple(high))
        if actions == "discrete":
            if m != 1:
                raise ValueError("actions='discrete' supports one asset")
            levels = sorted({_number("grid", g, 0.0, 1.0) for g in grid})
            if len(levels) < 2 or levels[0] != 0.0 or levels[-1] != 1.0:
                raise ValueError("grid needs at least two fractions and must include 0 and 1")
            self.grid = tuple(levels)
            self.action_space: Discrete | Box = Discrete(len(self.grid))
            self.action_names = tuple(f"sell_{g:g}" for g in self.grid)
        else:
            self.grid = ()
            self.action_space = Box.uniform(0.0, 1.0, m)
            self.action_names = tuple(f"sell_frac{s}" for s in suffix)
        self._episode = 0
        self._seed = self.seed
        self._rng = random.Random(0)
        self._k = self.steps  # finished until reset
        self._x = [0.0] * m
        self._perm = [0.0] * m
        self._diff = [0.0] * m
        self._z_eta = self._z_sigma = 0.0
        self._cum: dict[str, float] = {}

    # -- construction ---------------------------------------------------------------
    @staticmethod
    def _broadcast(
        name: str, value: object, low: float, m: int, *, open_low: bool = False
    ) -> list[float]:
        values = _per_asset(name, value, low, open_low=open_low)
        if len(values) == 1:
            return values * m
        if len(values) != m:
            raise ValueError(f"{name} must be a number or have {m} entries (one per asset)")
        return values

    @staticmethod
    def _correlation(value: object, m: int) -> Matrix:
        if value is None:
            return [[1.0 if i == j else 0.0 for j in range(m)] for i in range(m)]
        if not isinstance(value, Sequence) or len(value) != m:
            raise ValueError(f"correlation must be a {m}x{m} matrix")
        out: Matrix = []
        for row in value:
            if not isinstance(row, Sequence) or len(row) != m:
                raise ValueError(f"correlation must be a {m}x{m} matrix")
            out.append([_number("correlation", v, -1.0, 1.0) for v in row])
        for i in range(m):
            if out[i][i] != 1.0:
                raise ValueError("correlation must have ones on the diagonal")
            for j in range(i):
                if abs(out[i][j] - out[j][i]) > 1e-12:
                    raise ValueError("correlation must be symmetric")
        _cholesky(out)
        return out

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> LiquidationEnv:
        """Build from a JSON-ready mapping; unknown keys and invalid values raise ``ValueError``."""
        if not isinstance(config, Mapping):
            raise ValueError("config must be a mapping")
        unknown = sorted(set(config) - _CONFIG_KEYS)
        if unknown:
            raise ValueError(f"unknown config keys {unknown}; allowed: {sorted(_CONFIG_KEYS)}")
        return cls(**dict(config))

    # -- closed forms of the nominal model -----------------------------------------
    def ac_holdings(self, risk_aversion: float | None = None) -> list[list[float]]:
        """AC optimal holdings ``x_0 .. x_N`` (one list per time, one entry per asset)."""
        lam = self.risk_aversion if risk_aversion is None else risk_aversion
        if self.n_assets == 1:
            x = ac_trajectory(
                self.shares[0], self.steps, self.horizon, self.sigma[0], self.eta[0],
                self.gamma[0], lam,
            )  # fmt: skip
            return [[v] for v in x]
        return ac_multi_trajectory(
            self.shares, self.steps, self.horizon, self.covariance, self.eta, self.gamma, lam
        )

    def twap_holdings(self) -> list[list[float]]:
        n = self.steps
        return [[x * (n - j) / n for x in self.shares] for j in range(n + 1)]

    def immediate_holdings(self) -> list[list[float]]:
        return [list(self.shares)] + [[0.0] * self.n_assets for _ in range(self.steps)]

    def schedule_cost(self, holdings: Sequence[Sequence[float]]) -> dict[str, float]:
        """Nominal ``expected_cost`` and ``variance`` (dollars) of a schedule, and the AC
        ``utility = expected_cost + risk_aversion * variance``."""
        e, v = ac_multi_cost_variance(
            holdings, self.horizon, self.covariance, self.eta, self.gamma, self.epsilon
        )
        return {"expected_cost": e, "variance": v, "utility": e + self.risk_aversion * v}

    def frontier(self, risk_aversions: Sequence[float]) -> list[dict[str, float]]:
        """Efficient frontier rows (``risk_aversion``, ``expected_cost``, ``variance``)."""
        rows = []
        for lam in risk_aversions:
            cost = self.schedule_cost(self.ac_holdings(lam))
            rows.append(
                {
                    "risk_aversion": float(lam),
                    "expected_cost": cost["expected_cost"],
                    "variance": cost["variance"],
                }
            )
        return rows

    # -- Env API --------------------------------------------------------------------
    def _ar(self, z: float, vol: float) -> float:
        if vol == 0.0:
            return 0.0
        rho = self.persistence
        return rho * z + vol * math.sqrt(1.0 - rho * rho) * self._rng.gauss(0.0, 1.0)

    def _mults(self) -> tuple[float, float]:
        eta = math.exp(self._z_eta - 0.5 * self.liquidity_vol**2)
        sig = math.exp(self._z_sigma - 0.5 * self.volatility_vol**2)
        return eta, sig

    def _observe(self) -> Observation:
        eta_m, sig_m = self._mults()
        horizon_sqrt = math.sqrt(self.horizon)
        dev = []
        for i in range(self.n_assets):
            scale = self.sigma[i] * horizon_sqrt or 0.01 * self.s0[i]
            value = (self._diff[i] - self._perm[i]) / scale
            dev.append(min(max(value, -_DEV_CLIP), _DEV_CLIP))
        inventory = [min(max(x / s, 0.0), 1.0) for x, s in zip(self._x, self.shares, strict=True)]
        return tuple(
            float(v)
            for v in (
                (self.steps - self._k) / self.steps,
                *inventory,
                *dev,
                min(eta_m, _MULT_CLIP),
                min(sig_m, _MULT_CLIP),
            )
        )

    def reset(
        self, seed: int | None = None, options: Mapping[str, Any] | None = None
    ) -> tuple[Observation, Info]:
        if seed is not None:
            self._seed, self._episode = seed, 0
        self._rng = random.Random(self._seed * _SEED_STRIDE + self._episode)
        self._episode += 1
        self._k = 0
        self._x = list(self.shares)
        self._perm = [0.0] * self.n_assets
        self._diff = [0.0] * self.n_assets
        self._z_eta = self.liquidity_vol * self._rng.gauss(0.0, 1.0) if self.liquidity_vol else 0.0
        self._z_sigma = (
            self.volatility_vol * self._rng.gauss(0.0, 1.0) if self.volatility_vol else 0.0
        )
        self._cum = {"shortfall": 0.0, "risk_cost": 0.0}
        return self._observe(), {"step": 0, "remaining_frac": 1.0}

    def _fractions(self, action: Action) -> list[float]:
        if isinstance(self.action_space, Discrete):
            if not self.action_space.contains(action):
                raise ValueError(f"action must be an int in [0, {self.action_space.n - 1}]")
            return [self.grid[action]]  # type: ignore[index]
        if not isinstance(action, Sequence) or len(action) != self.n_assets:
            raise ValueError(f"action must be a sequence of {self.n_assets} fractions")
        out = []
        for v in action:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ValueError("action fractions must be finite numbers")
            out.append(min(max(float(v), 0.0), 1.0))
        return out

    def step(self, action: Action) -> StepResult:
        if self._k >= self.steps:
            raise RuntimeError("episode is over; call reset()")
        fractions = self._fractions(action)
        last = self._k == self.steps - 1
        eta_m, sig_m = self._mults()
        tau = self.tau
        m = self.n_assets
        trades = [self._x[i] if last else fractions[i] * self._x[i] for i in range(m)]
        forced = last and any(f < 1.0 and x > 0.0 for f, x in zip(fractions, self._x, strict=True))
        perm_c = timing_c = spread_c = temp_c = 0.0
        for i in range(m):
            n = trades[i]
            perm_c += n * self._perm[i]
            timing_c -= n * self._diff[i]
            spread_c += self.epsilon[i] * n
            temp_c += self.eta[i] * eta_m * n * n / tau
        shortfall = perm_c + timing_c + spread_c + temp_c
        for i in range(m):
            self._x[i] = 0.0 if last else self._x[i] - trades[i]
        risk = (
            self.risk_aversion
            * tau
            * sig_m**2
            * sum(
                self.covariance[i][j] * self._x[i] * self._x[j] for i in range(m) for j in range(m)
            )
        )
        # the diffusion of this period hits the remaining inventory; permanent impact is lasting
        xi = [self._rng.gauss(0.0, 1.0) for _ in range(m)]
        scale = math.sqrt(tau) * sig_m
        for i in range(m):
            shock = sum(self._chol[i][j] * xi[j] for j in range(i + 1))
            self._diff[i] += self.sigma[i] * scale * shock
            self._perm[i] += self.gamma[i] * trades[i]
        self._k += 1
        self._z_eta = self._ar(self._z_eta, self.liquidity_vol)
        self._z_sigma = self._ar(self._z_sigma, self.volatility_vol)
        self._cum["shortfall"] += shortfall
        self._cum["risk_cost"] += risk
        done = self._k >= self.steps
        remaining = sum(x * p for x, p in zip(self._x, self.s0, strict=True)) / self.notional
        info: Info = {
            "step": self._k,
            "shortfall_step": shortfall,
            "perm_cost": perm_c,
            "timing_cost": timing_c,
            "spread_cost": spread_c,
            "temp_cost": temp_c,
            "risk_penalty": risk,
            "shortfall": self._cum["shortfall"],
            "shortfall_bps": self._cum["shortfall"] / self.notional * 1e4,
            "risk_cost": self._cum["risk_cost"],
            "traded_value_frac": sum(n * p for n, p in zip(trades, self.s0, strict=True))
            / self.notional,
            "remaining_frac": remaining,
            "eta_mult": eta_m,
            "sigma_mult": sig_m,
            "forced": bool(forced),
        }
        for i in range(m):
            info[f"inventory_frac_{i}"] = self._x[i] / self.shares[i]
        reward = -(shortfall + risk) / self.notional * 1e4
        return self._observe(), float(reward), done, False, info


# ---------------------------------------------------------------------------- baselines
def baseline_policies(env: LiquidationEnv, risk_aversion: float | None = None) -> dict[str, Any]:
    """``ac`` (optimal static trajectory for ``risk_aversion``, default the env's), ``twap``,
    ``immediate`` and ``cartea_jaimungal`` (the continuous-time Cartea-Jaimungal schedule of
    :mod:`vietquant.rl.analytic` per asset with ``k = eta``, ``phi = risk_aversion sigma^2`` and
    no terminal inventory; correlations are ignored), as ``policy(observation, info=None)``
    callables for ``compare_policies``.

    Each sells the fraction of the *planned* remaining inventory that the plan trades in the
    current period, identified from ``time_left``; policies are open-loop, so they ignore the
    realised prices, liquidity and volatility.
    """
    n = env.steps

    from vietquant.rl.analytic import CarteaJaimungalExecution

    lam = env.risk_aversion if risk_aversion is None else risk_aversion
    cj = [
        CarteaJaimungalExecution(
            initial=env.shares[i],
            horizon=env.horizon,
            k=env.eta[i],
            phi=lam * env.sigma[i] ** 2,
        )
        for i in range(env.n_assets)
    ]
    cj_holdings = [[ex.inventory(env.horizon * j / n) for ex in cj] for j in range(n + 1)]

    def fractions_of(holdings: Sequence[Sequence[float]]) -> list[tuple[float, ...]]:
        out = []
        for k in range(1, n + 1):
            out.append(
                tuple(
                    0.0 if holdings[k - 1][i] <= 0.0 else 1.0 - holdings[k][i] / holdings[k - 1][i]
                    for i in range(env.n_assets)
                )
            )
        return out

    def build(holdings: Sequence[Sequence[float]]) -> Any:
        plan = fractions_of(holdings)

        def policy(observation: Sequence[float], info: Mapping[str, Any] | None = None) -> Any:
            k = min(max(n - round(observation[0] * n), 0), n - 1)
            fractions = plan[k]
            if env.actions == "discrete":
                return min(range(len(env.grid)), key=lambda g: abs(env.grid[g] - fractions[0]))
            return tuple(min(max(f, 0.0), 1.0) for f in fractions)

        return policy

    return {
        "ac": build(env.ac_holdings(risk_aversion)),
        "twap": build(env.twap_holdings()),
        "immediate": build(env.immediate_holdings()),
        "cartea_jaimungal": build(cj_holdings),
    }


__all__ = [
    "DEFAULT_GRID",
    "LiquidationEnv",
    "ac_cost_variance",
    "ac_frontier",
    "ac_multi_cost_variance",
    "ac_multi_trajectory",
    "ac_trajectory",
    "baseline_policies",
    "eigh",
]
