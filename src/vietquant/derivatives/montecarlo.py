"""Monte Carlo pricing under (multi-asset) geometric Brownian motion with variance reduction.

* :class:`GBMModel` / :func:`simulate_gbm_paths` - exact log-Euler (the GBM transition is
  lognormal, so there is no time-discretisation error except for path-dependent monitoring).
* Variance reduction: antithetic variates, control variates with the optimal coefficient
  ``beta = Cov(Y, C) / Var(C)`` estimated from the same sample, and randomised quasi-Monte
  Carlo (Sobol' with Matousek scramble, ``n_rep`` independent randomisations, Brownian-bridge
  path construction) with a replicate-based standard error.
* Payoffs: European, discretely monitored arithmetic Asian (with the Kemna-Vorst geometric
  Asian control variate and its closed form), single barrier knock-out (Brownian-bridge
  crossing probability, or the Broadie-Glasserman-Kou continuity correction) and baskets
  (with the geometric-basket control variate).
* Closed forms: :func:`geometric_asian_price`, :func:`barrier_knock_out_price`
  (Reiner and Rubinstein 1991, in Haug's parametrisation).
* Greeks: pathwise delta/vega, likelihood-ratio delta/gamma and adjoint-AD delta/vega/rho
  (:func:`mc_greeks`).
* :func:`mlmc_gbm` - multilevel Monte Carlo with Euler discretisation and level-adaptive sample
  sizes (Giles 2008).

References:
    Kemna, A. G. Z. and Vorst, A. C. F. (1990), "A pricing method for options based on average
    asset values", J. Banking & Finance 14, 113-129, doi:10.1016/0378-4266(90)90039-5.
    Reiner, E. and Rubinstein, M. (1991), "Breaking down the barriers", Risk, September 1991.
    Haug, E. G. (1997), The Complete Guide to Option Pricing Formulas, McGraw-Hill, ch. 2.
    Broadie, M., Glasserman, P. and Kou, S. (1997), "A continuity correction for discrete barrier
    options", Math. Finance 7(4), 325-349, doi:10.1111/1467-9965.00035.
    Beaglehole, D., Dybvig, P. and Zhou, G. (1997), "Going to extremes: correcting simulation bias
    in exotic option valuation", Financial Analysts J. 53(1), 62-68.
    Glasserman, P. (2004), Monte Carlo Methods in Financial Engineering, Springer, ch. 3-7.
    Giles, M. B. (2008), "Multilevel Monte Carlo path simulation", Operations Research 56(3),
    607-617, doi:10.1287/opre.1070.0496.
    Giles, M. and Glasserman, P. (2006), "Smoking adjoints: fast Monte Carlo Greeks", Risk 19(1).

Units: times in years, rates and volatilities annualised decimals, prices in the units of the
underlying.  Everything is seeded (``random.Random``), so equal inputs give equal outputs.  The
engine simulates forward from the given spot and never looks ahead; payoffs are evaluated on
complete simulated paths by construction.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal

from vietquant.numerics.aad import exp as aad_exp
from vietquant.numerics.aad import relu as aad_relu
from vietquant.numerics.aad import value_and_grad
from vietquant.numerics.linalg import cholesky, solve
from vietquant.numerics.sobol import MAX_SOBOL_DIM, Sobol, brownian_bridge
from vietquant.stats.copulas import t_ppf
from vietquant.stats.distributions import normal_cdf, normal_ppf

Kind = Literal["call", "put"]
Path = Sequence[Sequence[float]]  # paths[asset][time], time 0 = spot
Payoff = Callable[[Path], float]

#: ``-zeta(1/2) / sqrt(2 pi)``: the Broadie-Glasserman-Kou barrier shift constant.
BGK_BETA = 0.5825971579390106


def _check_kind(kind: str) -> None:
    if kind not in ("call", "put"):
        raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")


def _intrinsic(x: float, strike: float, kind: str) -> float:
    return max(x - strike, 0.0) if kind == "call" else max(strike - x, 0.0)


# ------------------------------------------------------------------------------ closed forms
def _lognormal_option(m: float, v: float, strike: float, kind: str) -> float:
    """Undiscounted ``E[max(+-(X - K), 0)]`` for ``ln X ~ N(m, v)``."""
    _check_kind(kind)
    if v <= 0.0:
        return _intrinsic(math.exp(m), strike, kind)
    sd = math.sqrt(v)
    d1 = (m - math.log(strike) + v) / sd
    d2 = d1 - sd
    mean = math.exp(m + 0.5 * v)
    if kind == "call":
        return mean * normal_cdf(d1) - strike * normal_cdf(d2)
    return strike * normal_cdf(-d2) - mean * normal_cdf(-d1)


def geometric_asian_price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    vol: float,
    dividend: float = 0.0,
    n_fixings: int | None = None,
    kind: Kind = "call",
) -> float:
    """Geometric-average-price Asian option, closed form (Kemna and Vorst 1990).

    The average is ``G = exp(mean(ln S(t_i)))`` over ``t_i = i T / n``, ``i = 1..n``
    (``n_fixings``), or the continuous average when ``n_fixings is None``.  Then ``ln G`` is
    normal with mean ``ln S0 + (r - q - vol^2/2) T (n+1)/(2n)`` and variance
    ``vol^2 T (n+1)(2n+1)/(6 n^2)`` (``T/2`` and ``vol^2 T/3`` as ``n -> inf``).

    Args:
        spot, strike: price units.  maturity: years.  rate, dividend, vol: annual decimals.
        n_fixings: number of equally spaced fixings, or ``None`` for continuous averaging.
        kind: ``"call"`` or ``"put"``.

    Returns:
        Present value in price units.
    """
    _check_kind(kind)
    if min(spot, strike, maturity) <= 0.0 or vol < 0.0:
        raise ValueError("spot, strike, maturity must be > 0 and vol >= 0")
    if n_fixings is None:
        a, b = 0.5, 1.0 / 3.0
    else:
        if n_fixings < 1:
            raise ValueError("n_fixings must be >= 1")
        n = n_fixings
        a, b = (n + 1) / (2.0 * n), (n + 1) * (2 * n + 1) / (6.0 * n * n)
    m = math.log(spot) + (rate - dividend - 0.5 * vol * vol) * maturity * a
    v = vol * vol * maturity * b
    return math.exp(-rate * maturity) * _lognormal_option(m, v, strike, kind)


def barrier_knock_out_price(
    spot: float,
    strike: float,
    barrier: float,
    maturity: float,
    rate: float,
    vol: float,
    dividend: float = 0.0,
    kind: Kind = "call",
    direction: Literal["up", "down"] = "up",
    rebate: float = 0.0,
) -> float:
    """Continuously monitored single-barrier knock-out option (Reiner and Rubinstein 1991).

    Haug's (1997, section 2.10) decomposition ``A..D`` with ``phi = +1`` (call) / ``-1`` (put)
    and ``eta = +1`` (down) / ``-1`` (up); ``rebate`` is paid at the hit time.

    Args:
        spot, strike, barrier: price units; ``barrier`` must be below spot for ``down`` and
            above spot for ``up``.  maturity: years.  rate, dividend, vol: annual decimals.
        direction: ``"up"`` (knocked out when S rises to the barrier) or ``"down"``.
        rebate: cash paid on knock-out, price units.  Its closed form needs
            ``mu^2 + 2 r / vol^2 >= 0``; below that a positive rebate raises ``ValueError``
            (:func:`vietquant.derivatives.exotics.barrier_price` prices it by quadrature).

    Returns:
        Present value in price units.
    """
    _check_kind(kind)
    if direction not in ("up", "down"):
        raise ValueError("direction must be 'up' or 'down'")
    if min(spot, strike, barrier, maturity, vol) <= 0.0:
        raise ValueError("spot, strike, barrier, maturity and vol must be > 0")
    if (direction == "up" and spot >= barrier) or (direction == "down" and spot <= barrier):
        return rebate
    s, x, h, t, r, sg = spot, strike, barrier, maturity, rate, vol
    b = r - dividend
    phi = 1.0 if kind == "call" else -1.0
    eta = 1.0 if direction == "down" else -1.0
    st = sg * math.sqrt(t)
    mu = (b - 0.5 * sg * sg) / (sg * sg)
    x1 = math.log(s / x) / st + (1 + mu) * st
    x2 = math.log(s / h) / st + (1 + mu) * st
    y1 = math.log(h * h / (s * x)) / st + (1 + mu) * st
    y2 = math.log(h / s) / st + (1 + mu) * st
    carry, disc = math.exp((b - r) * t), math.exp(-r * t)
    n = normal_cdf

    def term_ab(xx: float) -> float:
        return phi * s * carry * n(phi * xx) - phi * x * disc * n(phi * xx - phi * st)

    def term_cd(yy: float) -> float:
        return phi * s * carry * (h / s) ** (2 * (mu + 1)) * n(eta * yy) - phi * x * disc * (
            h / s
        ) ** (2 * mu) * n(eta * yy - eta * st)

    f = 0.0
    if rebate != 0.0:
        lam2 = mu * mu + 2.0 * r / (sg * sg)
        if lam2 < 0.0:
            raise ValueError(
                "r is too negative for this closed form of a rebate paid at the hit; "
                "use exotics.barrier_price"
            )
        lam = math.sqrt(lam2)
        z = math.log(h / s) / st + lam * st
        f = rebate * (
            (h / s) ** (mu + lam) * n(eta * z)
            + (h / s) ** (mu - lam) * n(eta * z - 2 * eta * lam * st)
        )
    a, bb, c, d = term_ab(x1), term_ab(x2), term_cd(y1), term_cd(y2)
    if kind == "call" and direction == "down":
        return (a - c + f) if x > h else (bb - d + f)
    if kind == "call" and direction == "up":
        return f if x > h else (a - bb + c - d + f)
    if kind == "put" and direction == "up":
        return (bb - d + f) if x > h else (a - c + f)
    return (a - bb + c - d + f) if x > h else f


# ---------------------------------------------------------------------------------- model
@dataclass(frozen=True)
class GBMModel:
    """Multi-asset geometric Brownian motion ``dS_i = (r - q_i) S_i dt + vol_i S_i dW_i``.

    Attributes:
        spots: initial prices.  rate: risk-free rate (annual decimal, continuous).
        vols: annual volatilities.  dividends: continuous yields (default 0).
        corr: correlation matrix of the Brownian motions (``None`` = independent).
    """

    spots: tuple[float, ...]
    rate: float
    vols: tuple[float, ...]
    dividends: tuple[float, ...] = ()
    corr: tuple[tuple[float, ...], ...] | None = None
    _chol: tuple[tuple[float, ...], ...] | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        n = len(self.spots)
        object.__setattr__(self, "spots", tuple(float(x) for x in self.spots))
        object.__setattr__(self, "vols", tuple(float(x) for x in self.vols))
        divs = tuple(float(x) for x in self.dividends) or (0.0,) * n
        object.__setattr__(self, "dividends", divs)
        if n == 0 or len(self.vols) != n or len(divs) != n:
            raise ValueError("spots, vols and dividends must be non-empty and of equal length")
        if min(self.spots) <= 0.0 or min(self.vols) < 0.0:
            raise ValueError("spots must be > 0 and vols >= 0")
        if self.corr is not None:
            if len(self.corr) != n or any(len(row) != n for row in self.corr):
                raise ValueError("corr must be n x n")
            for i in range(n):
                if abs(self.corr[i][i] - 1.0) > 1e-12:
                    raise ValueError("corr must have a unit diagonal")
                for j in range(i):
                    if abs(self.corr[i][j] - self.corr[j][i]) > 1e-12:
                        raise ValueError("corr must be symmetric")
            try:
                chol = cholesky(self.corr)
            except Exception as exc:
                raise ValueError("corr must be positive definite") from exc
            object.__setattr__(self, "_chol", tuple(tuple(r) for r in chol))

    @classmethod
    def single(cls, spot: float, rate: float, vol: float, dividend: float = 0.0) -> GBMModel:
        """One-asset model."""
        return cls((spot,), rate, (vol,), (dividend,))

    @property
    def n_assets(self) -> int:
        return len(self.spots)


@dataclass(frozen=True)
class MCConfig:
    """Sampling configuration.

    Attributes:
        n_paths: number of simulated paths (with ``antithetic`` they come in pairs, so
            ``n_paths // 2`` draws; with ``qmc`` split evenly over ``n_rep`` randomisations).
        seed: RNG seed.  antithetic: pair every draw ``z`` with ``-z``.
        qmc: use scrambled Sobol' points (at most 256 dimensions = assets x steps).
        n_rep: number of independent randomisations of the QMC point set; the standard error
            is the spread of their means.  Use ``n_paths / n_rep`` a power of two for best rates.
        bridge: Brownian-bridge path construction; ``None`` = on for QMC, off otherwise.
        level: two-sided confidence level of the reported interval.
    """

    n_paths: int = 10_000
    seed: int = 0
    antithetic: bool = False
    qmc: bool = False
    n_rep: int = 16
    bridge: bool | None = None
    level: float = 0.95

    def __post_init__(self) -> None:
        if self.n_paths < 2 or self.n_rep < 2 or not 0.0 < self.level < 1.0:
            raise ValueError("n_paths >= 2, n_rep >= 2 and 0 < level < 1 are required")


@dataclass(frozen=True)
class MCResult:
    """Monte Carlo estimate.

    Attributes:
        price: discounted estimate.  stderr: its standard error.
        ci_low, ci_high: confidence interval at ``MCConfig.level`` (normal quantile; Student-t
            with ``n_rep - 1`` degrees of freedom when ``qmc=True``).
        n_paths: simulated paths actually used.
        betas: control-variate coefficients (empty without controls).
        raw_stderr: standard error without the control variate (equals ``stderr`` if none).
    """

    price: float
    stderr: float
    ci_low: float
    ci_high: float
    n_paths: int
    betas: tuple[float, ...] = ()
    raw_stderr: float = 0.0


# ----------------------------------------------------------------------------------- engine
class _Setup:
    def __init__(self, model: GBMModel, maturity: float, n_steps: int, config: MCConfig) -> None:
        if maturity <= 0.0 or n_steps < 1:
            raise ValueError("maturity must be > 0 and n_steps >= 1")
        self.model, self.n_steps, self.config = model, n_steps, config
        self.dt = maturity / n_steps
        self.sqdt = math.sqrt(self.dt)
        self.times = tuple(self.dt * (i + 1) for i in range(n_steps))
        self.dim = model.n_assets * n_steps
        self.bridge = config.qmc if config.bridge is None else config.bridge
        if config.qmc and self.dim > MAX_SOBOL_DIM:
            raise ValueError(f"QMC needs assets x steps <= {MAX_SOBOL_DIM}, got {self.dim}")

    def eps(self, z: Sequence[float]) -> list[list[float]]:
        """Correlated standard-normal increments ``eps[asset][step]`` from the flat draw ``z``."""
        na = self.model.n_assets
        rows: list[list[float]] = []
        for a in range(na):
            za = z[a::na]
            if self.bridge:
                w = brownian_bridge(za, self.times)
                prev, e = 0.0, []
                for x in w:
                    e.append((x - prev) / self.sqdt)
                    prev = x
                rows.append(e)
            else:
                rows.append(list(za))
        ch = self.model._chol
        if ch is None:
            return rows
        return [
            [sum(ch[a][b] * rows[b][j] for b in range(a + 1)) for j in range(self.n_steps)]
            for a in range(na)
        ]

    def paths(self, eps: Sequence[Sequence[float]]) -> list[list[float]]:
        m = self.model
        out = []
        for a in range(m.n_assets):
            vol = m.vols[a]
            drift = (m.rate - m.dividends[a] - 0.5 * vol * vol) * self.dt
            sd = vol * self.sqdt
            s = m.spots[a]
            row = [s]
            for e in eps[a]:
                s *= math.exp(drift + sd * e)
                row.append(s)
            out.append(row)
        return out

    def draws(self):
        """Yield ``(replicate, [eps, antithetic eps])`` for every draw."""
        cfg = self.config
        n_draws = cfg.n_paths // 2 if cfg.antithetic else cfg.n_paths
        if cfg.qmc:
            per = n_draws // cfg.n_rep
            if per < 1:
                raise ValueError("n_paths too small for n_rep randomisations")
            root = random.Random(cfg.seed)
            for rep in range(cfg.n_rep):
                sob = Sobol(self.dim, scramble="owen", seed=root.getrandbits(48))
                for _ in range(per):
                    z = sob.next_normals()
                    yield rep, self._pair(z)
        else:
            rng = random.Random(cfg.seed)
            for _ in range(n_draws):
                z = [rng.gauss(0.0, 1.0) for _ in range(self.dim)]
                yield 0, self._pair(z)

    def _pair(self, z: list[float]) -> list[list[list[float]]]:
        out = [self.eps(z)]
        if self.config.antithetic:
            out.append(self.eps([-x for x in z]))
        return out


def _critical_value(cfg: MCConfig) -> float:
    """Two-sided critical value: Student-t with ``n_rep - 1`` dof for QMC, else normal."""
    p = 0.5 + 0.5 * cfg.level
    return t_ppf(p, cfg.n_rep - 1) if cfg.qmc else normal_ppf(p)


def _mean_sd(xs: Sequence[float]) -> tuple[float, float]:
    n = len(xs)
    mean = math.fsum(xs) / n
    if n < 2:
        return mean, 0.0
    return mean, math.sqrt(math.fsum((x - mean) ** 2 for x in xs) / (n - 1))


def _estimate(
    values: Sequence[float], reps: Sequence[int], qmc: bool, n_rep: int
) -> tuple[float, float]:
    """Mean and standard error: iid formula, or spread of replicate means for QMC."""
    if not qmc:
        mean, sd = _mean_sd(values)
        return mean, sd / math.sqrt(len(values))
    sums = [0.0] * n_rep
    cnt = [0] * n_rep
    for v, r in zip(values, reps, strict=True):
        sums[r] += v
        cnt[r] += 1
    means = [s / c for s, c in zip(sums, cnt, strict=True)]
    mean, sd = _mean_sd(means)
    return mean, sd / math.sqrt(n_rep)


def _optimal_betas(y: Sequence[float], cs: Sequence[Sequence[float]]) -> list[float]:
    """Least-squares control coefficients ``Cov(C)^-1 Cov(C, Y)``."""
    n = len(y)
    my = math.fsum(y) / n
    mc = [math.fsum(c) / n for c in cs]
    k = len(cs)
    cov = [
        [
            math.fsum((cs[i][t] - mc[i]) * (cs[j][t] - mc[j]) for t in range(n)) / (n - 1)
            for j in range(k)
        ]
        for i in range(k)
    ]
    rhs = [
        math.fsum((cs[i][t] - mc[i]) * (y[t] - my) for t in range(n)) / (n - 1) for i in range(k)
    ]
    if k == 1:
        return [rhs[0] / cov[0][0] if cov[0][0] > 0.0 else 0.0]
    return solve(cov, rhs)


def _run(
    setup: _Setup,
    fn: Callable[[Path], Sequence[float]],
    n_targets: int,
    control_means: Sequence[float],
    discount: float,
) -> list[MCResult]:
    """Evaluate ``fn(path) -> [targets..., controls...]`` over the sampling plan."""
    cfg = setup.config
    n_cols = n_targets + len(control_means)
    cols: list[list[float]] = [[] for _ in range(n_cols)]
    reps: list[int] = []
    for rep, epss in setup.draws():
        acc = [0.0] * n_cols
        for eps in epss:
            row = fn(setup.paths(eps))
            for i in range(n_cols):
                acc[i] += row[i]
        k = len(epss)
        for i in range(n_cols):
            cols[i].append(acc[i] / k)
        reps.append(rep)
    n_used = len(reps) * (2 if cfg.antithetic else 1)
    z = _critical_value(cfg)
    results = []
    controls = cols[n_targets:]
    for t in range(n_targets):
        y = cols[t]
        raw_mean, raw_se = _estimate(y, reps, cfg.qmc, cfg.n_rep)
        betas: list[float] = []
        if controls:
            betas = _optimal_betas(y, controls)
            adj = [
                y[i] - sum(b * (controls[j][i] - control_means[j]) for j, b in enumerate(betas))
                for i in range(len(y))
            ]
            mean, se = _estimate(adj, reps, cfg.qmc, cfg.n_rep)
        else:
            mean, se = raw_mean, raw_se
        price, se_d, raw_d = mean * discount, se * discount, raw_se * discount
        results.append(
            MCResult(price, se_d, price - z * se_d, price + z * se_d, n_used, tuple(betas), raw_d)
        )
    return results


def simulate_gbm_paths(
    model: GBMModel, maturity: float, n_steps: int, config: MCConfig = MCConfig()
) -> list[list[list[float]]]:
    """Simulate exact GBM paths: ``paths[path][asset][j]`` with ``j = 0`` the spot.

    Antithetic partners follow their originals.  Times are ``j * maturity / n_steps`` years.
    """
    setup = _Setup(model, maturity, n_steps, config)
    return [setup.paths(eps) for _, epss in setup.draws() for eps in epss]


# ------------------------------------------------------------------------------ payoff builders
def european_payoff(strike: float, kind: Kind = "call", asset: int = 0) -> Payoff:
    """Payoff of a European option on the last point of ``asset``'s path (undiscounted)."""
    _check_kind(kind)
    return lambda path: _intrinsic(path[asset][-1], strike, kind)


def asian_payoff(strike: float, kind: Kind = "call", asset: int = 0) -> Payoff:
    """Arithmetic average-price Asian payoff over fixings ``1..n`` (the spot is not averaged)."""
    _check_kind(kind)

    def f(path: Path) -> float:
        row = path[asset]
        return _intrinsic(math.fsum(row[1:]) / (len(row) - 1), strike, kind)

    return f


def geometric_asian_payoff(strike: float, kind: Kind = "call", asset: int = 0) -> Payoff:
    """Geometric average-price Asian payoff over fixings ``1..n``."""
    _check_kind(kind)

    def f(path: Path) -> float:
        row = path[asset]
        g = math.exp(math.fsum(math.log(x) for x in row[1:]) / (len(row) - 1))
        return _intrinsic(g, strike, kind)

    return f


def basket_payoff(weights: Sequence[float], strike: float, kind: Kind = "call") -> Payoff:
    """Arithmetic basket ``max(+-(sum_i w_i S_i(T) - K), 0)`` (undiscounted)."""
    _check_kind(kind)
    w = tuple(weights)
    return lambda path: _intrinsic(
        sum(wi * p[-1] for wi, p in zip(w, path, strict=True)), strike, kind
    )


def barrier_payoff(
    strike: float,
    barrier: float,
    vol: float,
    dt: float,
    kind: Kind = "call",
    direction: Literal["up", "down"] = "up",
    correction: Literal["bridge", "bgk", "none"] = "bridge",
    asset: int = 0,
) -> Payoff:
    """Knock-out payoff on a discretely sampled path, optionally corrected to continuous monitoring.

    * ``"bridge"`` - the vanilla payoff is multiplied by the Brownian-bridge probability that
      the continuous path stayed on the safe side between each pair of grid points,
      ``1 - exp(-2 ln(B/S_i) ln(B/S_{i+1}) / (vol^2 dt))`` (Glasserman 2004, section 6.4):
      a conditional expectation, unbiased for the continuous barrier.
    * ``"bgk"`` - barrier moved towards the spot by ``exp(-+0.5826 vol sqrt(dt))`` (up/down;
      Beaglehole-Dybvig-Zhou / Broadie-Glasserman-Kou continuity correction), bias ``o(sqrt(dt))``.
    * ``"none"`` - discrete monitoring on the grid only.

    Args:
        strike, barrier: price units.  vol: annual volatility of ``asset``.  dt: step in years.
    """
    _check_kind(kind)
    if direction not in ("up", "down"):
        raise ValueError("direction must be 'up' or 'down'")
    if correction not in ("bridge", "bgk", "none"):
        raise ValueError("correction must be 'bridge', 'bgk' or 'none'")
    up = direction == "up"
    b_eff = barrier
    if correction == "bgk":
        b_eff = barrier * math.exp((-BGK_BETA if up else BGK_BETA) * vol * math.sqrt(dt))
    log_b = math.log(b_eff)
    inv = 2.0 / (vol * vol * dt) if vol > 0.0 else math.inf

    def f(path: Path) -> float:
        row = path[asset]
        weight = 1.0
        prev = math.log(row[0]) - log_b if not up else log_b - math.log(row[0])
        if prev <= 0.0:
            return 0.0
        for s in row[1:]:
            cur = log_b - math.log(s) if up else math.log(s) - log_b
            if cur <= 0.0:
                return 0.0
            if correction == "bridge":
                weight *= 1.0 - math.exp(-inv * prev * cur)
            prev = cur
        return weight * _intrinsic(row[-1], strike, kind)

    return f


# ------------------------------------------------------------------------------- pricing API
def mc_price(
    model: GBMModel,
    maturity: float,
    n_steps: int,
    payoff: Payoff,
    controls: Sequence[tuple[Payoff, float]] = (),
    config: MCConfig = MCConfig(),
) -> MCResult:
    """Monte Carlo price of ``payoff`` paid at ``maturity``.

    Args:
        model: :class:`GBMModel`.  maturity: years.  n_steps: equally spaced time steps.
        payoff: ``payoff(paths) -> float`` on ``paths[asset][j]`` (undiscounted, price units).
        controls: ``(function, expected_value)`` pairs; ``expected_value`` is the *undiscounted*
            exact mean of ``function(paths)``.  The coefficient is the least-squares optimum
            estimated from the same sample (bias ``O(1/n)``).
        config: :class:`MCConfig`.

    Returns:
        :class:`MCResult` with discounted price, standard error and confidence interval.
    """
    setup = _Setup(model, maturity, n_steps, config)
    fns = [payoff, *(c[0] for c in controls)]
    means = [c[1] for c in controls]
    return _run(setup, lambda p: [f(p) for f in fns], 1, means, math.exp(-model.rate * maturity))[0]


def _terminal_control(model: GBMModel, maturity: float, asset: int) -> tuple[Payoff, float]:
    fwd = model.spots[asset] * math.exp((model.rate - model.dividends[asset]) * maturity)
    return (lambda path: path[asset][-1]), fwd


def mc_european(
    model: GBMModel,
    strike: float,
    maturity: float,
    kind: Kind = "call",
    *,
    asset: int = 0,
    n_steps: int = 1,
    control_variate: bool = False,
    config: MCConfig = MCConfig(),
) -> MCResult:
    """European option on one asset; optional control variate ``S_T`` with mean ``F``."""
    controls = [_terminal_control(model, maturity, asset)] if control_variate else []
    return mc_price(
        model, maturity, n_steps, european_payoff(strike, kind, asset), controls, config
    )


def mc_asian(
    model: GBMModel,
    strike: float,
    maturity: float,
    n_steps: int,
    kind: Kind = "call",
    *,
    asset: int = 0,
    control_variate: bool = True,
    config: MCConfig = MCConfig(),
) -> MCResult:
    """Arithmetic average-price Asian with ``n_steps`` equally spaced fixings.

    ``control_variate=True`` uses the geometric Asian payoff with the exact Kemna-Vorst mean
    (:func:`geometric_asian_price`), which is usually correlated above 0.99 with the arithmetic
    payoff.
    """
    controls = []
    if control_variate:
        a, b = (
            (n_steps + 1) / (2.0 * n_steps),
            (n_steps + 1) * (2 * n_steps + 1) / (6.0 * n_steps * n_steps),
        )
        vol = model.vols[asset]
        m = (
            math.log(model.spots[asset])
            + (model.rate - model.dividends[asset] - 0.5 * vol * vol) * maturity * a
        )
        mean = _lognormal_option(m, vol * vol * maturity * b, strike, kind)
        controls.append((geometric_asian_payoff(strike, kind, asset), mean))
    return mc_price(model, maturity, n_steps, asian_payoff(strike, kind, asset), controls, config)


def mc_barrier(
    model: GBMModel,
    strike: float,
    barrier: float,
    maturity: float,
    n_steps: int,
    kind: Kind = "call",
    *,
    direction: Literal["up", "down"] = "up",
    correction: Literal["bridge", "bgk", "none"] = "bridge",
    asset: int = 0,
    config: MCConfig = MCConfig(),
) -> MCResult:
    """Single-barrier knock-out option (see :func:`barrier_payoff` for ``correction``).

    Compare with :func:`barrier_knock_out_price` (continuous monitoring, no rebate).
    """
    pay = barrier_payoff(
        strike, barrier, model.vols[asset], maturity / n_steps, kind, direction, correction, asset
    )
    return mc_price(model, maturity, n_steps, pay, (), config)


def mc_basket(
    model: GBMModel,
    weights: Sequence[float],
    strike: float,
    maturity: float,
    kind: Kind = "call",
    *,
    n_steps: int = 1,
    control_variate: bool = True,
    config: MCConfig = MCConfig(),
) -> MCResult:
    """Arithmetic basket option ``max(+-(sum w_i S_i(T) - K), 0)``.

    The control variate is the geometric basket ``prod S_i^{u_i}`` (``u = w / sum w``, requires
    positive weights), which is lognormal so its option value is exact.
    """
    w = tuple(float(x) for x in weights)
    if len(w) != model.n_assets:
        raise ValueError("one weight per asset is required")
    controls = []
    if control_variate:
        if min(w) <= 0.0:
            raise ValueError("the geometric-basket control variate requires positive weights")
        tot = sum(w)
        u = [x / tot for x in w]
        n = model.n_assets
        m = sum(
            u[i]
            * (
                math.log(model.spots[i])
                + (model.rate - model.dividends[i] - 0.5 * model.vols[i] ** 2) * maturity
            )
            for i in range(n)
        )
        corr = model.corr or tuple(
            tuple(1.0 if i == j else 0.0 for j in range(n)) for i in range(n)
        )
        v = maturity * sum(
            u[i] * u[j] * model.vols[i] * model.vols[j] * corr[i][j]
            for i in range(n)
            for j in range(n)
        )
        k = strike / tot
        mean = _lognormal_option(m, v, k, kind)

        def geo(path: Path) -> float:
            g = math.exp(sum(u[i] * math.log(path[i][-1]) for i in range(n)))
            return _intrinsic(g, k, kind)

        controls.append((lambda p: tot * geo(p), tot * mean))
    return mc_price(model, maturity, n_steps, basket_payoff(w, strike, kind), controls, config)


# ----------------------------------------------------------------------------------- Greeks
@dataclass(frozen=True)
class GreeksResult:
    """Price and Greeks estimated on the same paths.

    Attributes:
        price: :class:`MCResult` of the option value.
        greeks: name -> :class:`MCResult`; ``delta`` is ``dV/dS0``, ``vega`` is ``dV/dvol`` per
            unit volatility (1.00 = 100 vol points), ``gamma`` is ``d2V/dS0^2``, ``rho`` is
            ``dV/dr`` per unit rate.
    """

    price: MCResult
    greeks: dict[str, MCResult]


def mc_greeks(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    vol: float,
    dividend: float = 0.0,
    kind: Kind = "call",
    *,
    method: Literal["pathwise", "lr", "aad"] = "pathwise",
    product: Literal["european", "asian"] = "european",
    n_steps: int = 1,
    config: MCConfig = MCConfig(),
) -> GreeksResult:
    """Monte Carlo Greeks for a European or arithmetic Asian option under GBM.

    Methods (Glasserman 2004, ch. 7; Giles-Glasserman 2006):

    * ``"pathwise"`` - differentiate the path: ``delta`` and ``vega``; unbiased for payoffs
      that are a.s. differentiable (calls/puts, not digitals).
    * ``"lr"`` - likelihood ratio on the first-step density: ``delta`` and ``gamma``; valid for
      any payoff but higher variance, and ``gamma`` variance grows like ``1/dt^2``.
    * ``"aad"`` - reverse-mode AD of the whole discounted payoff via :mod:`vietquant.numerics.aad`
      for ``delta``, ``vega`` and ``rho`` in one backward sweep.

    ``european`` forces ``n_steps = 1`` (exact).  Asian averages fixings ``1..n_steps``.
    """
    _check_kind(kind)
    if method not in ("pathwise", "lr", "aad"):
        raise ValueError("method must be 'pathwise', 'lr' or 'aad'")
    if product not in ("european", "asian"):
        raise ValueError("product must be 'european' or 'asian'")
    if min(spot, strike, maturity) <= 0.0 or vol <= 0.0:
        raise ValueError("spot, strike, maturity and vol must be > 0")
    n = 1 if product == "european" else n_steps
    model = GBMModel.single(spot, rate, vol, dividend)
    setup = _Setup(model, maturity, n, config)
    disc = math.exp(-rate * maturity)
    sign = 1.0 if kind == "call" else -1.0
    drift = rate - dividend - 0.5 * vol * vol
    dt, sqdt = setup.dt, setup.sqdt

    def avg_and_sens(eps: Sequence[float]) -> tuple[float, float]:
        """Average A and sum_i S_i (W_i - vol t_i) / n (dA / dvol)."""
        s, w, a, dv = spot, 0.0, 0.0, 0.0
        for i, e in enumerate(eps, start=1):
            w += sqdt * e
            s = spot * math.exp(drift * dt * i + vol * w)
            a += s
            dv += s * (w - vol * dt * i)
        return a / n, dv / n

    names = {
        "pathwise": ["delta", "vega"],
        "lr": ["delta", "gamma"],
        "aad": ["delta", "vega", "rho"],
    }[method]

    def aad_value(s0, sg, r, eps: Sequence[float]):
        w, acc = 0.0, 0.0
        for i, e in enumerate(eps, start=1):
            w = w + sqdt * e
            acc = acc + s0 * aad_exp((r - dividend - 0.5 * sg * sg) * (dt * i) + sg * w)
        a = acc / n
        return aad_exp(-r * maturity) * aad_relu(a - strike if kind == "call" else strike - a)

    def row_from_eps(eps: Sequence[float]) -> list[float]:
        if method == "aad":
            val, g = value_and_grad(lambda s0, sg, r: aad_value(s0, sg, r, eps), [spot, vol, rate])
            return [val, *g]
        a, dv = avg_and_sens(eps)
        price = disc * _intrinsic(a, strike, kind)
        if method == "pathwise":
            live = (a > strike) if kind == "call" else (a < strike)
            if not live:
                return [price, 0.0, 0.0]
            return [price, disc * sign * a / spot, disc * sign * dv]
        e1 = eps[0]
        sd1 = vol * sqdt
        w_delta = e1 / (spot * sd1)
        w_gamma = (e1 * e1 - 1.0) / (spot * spot * sd1 * sd1) - e1 / (spot * spot * sd1)
        return [price, price * w_delta, price * w_gamma]

    cfg = config
    cols: list[list[float]] = [[] for _ in range(1 + len(names))]
    reps: list[int] = []
    for rep, epss in setup.draws():
        acc = [0.0] * len(cols)
        for eps in epss:
            row = row_from_eps(eps[0])
            for i, v in enumerate(row):
                acc[i] += v
        for i in range(len(cols)):
            cols[i].append(acc[i] / len(epss))
        reps.append(rep)
    n_used = len(reps) * (2 if cfg.antithetic else 1)
    z = _critical_value(cfg)
    out = []
    for c in cols:
        mean, se = _estimate(c, reps, cfg.qmc, cfg.n_rep)
        out.append(MCResult(mean, se, mean - z * se, mean + z * se, n_used, (), se))
    return GreeksResult(out[0], dict(zip(names, out[1:], strict=True)))


# -------------------------------------------------------------------------------------- MLMC
@dataclass(frozen=True)
class MLMCResult:
    """Multilevel Monte Carlo estimate (Giles 2008).

    Attributes:
        price: estimate of the discounted option value.  stderr: sampling standard error.
        epsilon: target RMSE.  levels: finest level ``L`` (``M**l`` Euler steps on level ``l``).
        n_samples: samples per level.  level_means / level_variances: mean and variance of
            ``P_l - P_{l-1}`` (``P_0`` on level 0) per level.
        cost: total fine-grid Euler steps used (a level ``l > 0`` sample costs ``M**l + M**(l-1)``).
        mc_samples, mc_cost: samples and steps a standard single-level Euler Monte Carlo would
            need for the same variance budget ``epsilon**2 / 2`` on the finest grid.
    """

    price: float
    stderr: float
    epsilon: float
    levels: int
    n_samples: tuple[int, ...]
    level_means: tuple[float, ...]
    level_variances: tuple[float, ...]
    cost: float
    mc_samples: int
    mc_cost: float


def mlmc_gbm(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    vol: float,
    dividend: float = 0.0,
    kind: Kind = "call",
    *,
    product: Literal["european", "asian"] = "european",
    epsilon: float = 0.05,
    seed: int = 0,
    refinement: int = 2,
    n_initial: int = 1000,
    max_level: int = 10,
) -> MLMCResult:
    """Multilevel Monte Carlo (Giles 2008) with Euler-Maruyama for a GBM option.

    Level ``l`` uses ``M**l`` steps; ``Y_l = P_fine - P_coarse`` shares Brownian increments
    (coarse increments are sums of ``M`` fine ones).  Sample sizes follow
    ``N_l = ceil(2 eps^-2 sqrt(V_l / C_l) sum_k sqrt(V_k C_k))`` and the finest level is
    extended until the weak-error estimate ``|Y_L| / (M - 1) < eps / sqrt 2`` (Euler: weak order 1).
    The ``european`` payoff uses the terminal price, ``asian`` the trapezoidal average of the
    continuous path.

    Args:
        epsilon: target root-mean-square error in price units.
        refinement: ``M >= 2``.  n_initial: pilot samples per level.  max_level: hard cap.
    """
    _check_kind(kind)
    if product not in ("european", "asian"):
        raise ValueError("product must be 'european' or 'asian'")
    if min(spot, strike, maturity, epsilon) <= 0.0 or vol <= 0.0 or refinement < 2:
        raise ValueError("positive spot/strike/maturity/epsilon/vol and refinement >= 2 required")
    m_ref = refinement
    disc = math.exp(-rate * maturity)
    rngs: dict[int, random.Random] = {}

    def payoff(path_sum: float, s_end: float, steps: int) -> float:
        if product == "european":
            return _intrinsic(s_end, strike, kind)
        return _intrinsic(path_sum / steps, strike, kind)

    def euler(incs: Sequence[float], dt: float) -> float:
        s = spot
        tot = 0.5 * s  # trapezoid: first half-weight
        n = len(incs)
        for i, dw in enumerate(incs):
            s *= 1.0 + (rate - dividend) * dt + vol * dw
            tot += s if i < n - 1 else 0.5 * s
        return payoff(tot, s, n)

    def sample(level: int, count: int) -> tuple[float, float, float, float]:
        """Sums of Y, Y^2, P_fine, P_fine^2 over ``count`` samples."""
        rng = rngs.setdefault(level, random.Random(seed * 1_000_003 + level))
        nf = m_ref**level
        dtf = maturity / nf
        sq = math.sqrt(dtf)
        sy = syy = sp = spp = 0.0
        for _ in range(count):
            fine = [sq * rng.gauss(0.0, 1.0) for _ in range(nf)]
            pf = euler(fine, dtf)
            if level == 0:
                y = pf
            else:
                coarse = [math.fsum(fine[i : i + m_ref]) for i in range(0, nf, m_ref)]
                y = pf - euler(coarse, dtf * m_ref)
            sy += y
            syy += y * y
            sp += pf
            spp += pf * pf
        return sy, syy, sp, spp

    def cost_of(level: int) -> float:
        return 1.0 if level == 0 else float(m_ref**level + m_ref ** (level - 1))

    L = 2
    n_l = [0] * (L + 1)
    s1 = [0.0] * (L + 1)
    s2 = [0.0] * (L + 1)
    p1 = [0.0] * (L + 1)
    p2 = [0.0] * (L + 1)
    todo = [n_initial] * (L + 1)
    while True:
        for lv in range(L + 1):
            if todo[lv] > 0:
                a, b, c, d = sample(lv, todo[lv])
                n_l[lv] += todo[lv]
                s1[lv] += a
                s2[lv] += b
                p1[lv] += c
                p2[lv] += d
        mean = [s1[i] / n_l[i] for i in range(L + 1)]
        var = [max(s2[i] / n_l[i] - mean[i] ** 2, 1e-30) for i in range(L + 1)]
        cst = [cost_of(i) for i in range(L + 1)]
        tot = math.fsum(math.sqrt(var[i] * cst[i]) for i in range(L + 1))
        want = [
            math.ceil(2.0 * epsilon**-2 * math.sqrt(var[i] / cst[i]) * tot) for i in range(L + 1)
        ]
        todo = [max(0, want[i] - n_l[i]) for i in range(L + 1)]
        if sum(todo) > 0.01 * sum(n_l):
            continue
        rng_levels = range(max(1, L - 2), L + 1)
        rem = max(m_ref ** (lv - L) * abs(mean[lv]) for lv in rng_levels) / (m_ref - 1.0)
        if rem <= epsilon / math.sqrt(2.0) or L >= max_level:
            break
        L += 1
        n_l.append(0)
        for arr in (s1, s2, p1, p2):
            arr.append(0.0)
        todo = [0] * L + [n_initial]
    price = disc * math.fsum(mean)
    stderr = disc * math.sqrt(math.fsum(var[i] / n_l[i] for i in range(L + 1)))
    cost = math.fsum(n_l[i] * cst[i] for i in range(L + 1))
    var_pf = max(p2[L] / n_l[L] - (p1[L] / n_l[L]) ** 2, 0.0)
    mc_samples = math.ceil(2.0 * var_pf * disc * disc / epsilon**2)
    return MLMCResult(
        price,
        stderr,
        epsilon,
        L,
        tuple(n_l),
        tuple(disc * x for x in mean),
        tuple(disc * disc * x for x in var),
        cost,
        mc_samples,
        float(mc_samples) * m_ref**L,
    )
