"""Heston (1993) model: semi-analytic prices and Greeks, calibration and QE Monte Carlo.

Pure Python (stdlib only).  The characteristic function is the Albrecher et al. little-trap
form in :class:`vietquant.derivatives.fourier.Heston`; this module adds what a desk needs on top:

* :class:`HestonModel` -- the same five parameters plus ``price`` (COS), ``greeks`` and
  Feller diagnostics.  Delta and gamma differentiate the COS sum analytically in the spot
  (the spot enters only the payoff coefficients); the vega is ``dV/dv0``, differentiating the
  characteristic function analytically (``cf = exp(v0 D(u) + ...)``).  No finite differences.
* :func:`heston_implied_vols` -- Black-Scholes implied-volatility grid, using the
  out-of-the-money option at each strike for accuracy.
* :func:`calibrate_heston` -- bounded Levenberg-Marquardt fit to implied vols or prices
  (central-difference Jacobian, one COS grid per maturity), with Feller diagnostics.
* :func:`heston_qe_paths` -- Andersen (2008) quadratic-exponential Monte Carlo with the
  martingale-corrected log-spot step.

References
----------
* S. Heston, "A closed-form solution for options with stochastic volatility", Rev. Financ.
  Stud. 6(2), 327-343 (1993), doi:10.1093/rfs/6.2.327.
* H. Albrecher, P. Mayer, W. Schoutens, J. Tistaert, "The little Heston trap", Wilmott
  (Jan 2007), 83-92.
* F. Fang, C. W. Oosterlee, SIAM J. Sci. Comput. 31(2), 826-848 (2008),
  doi:10.1137/080718061 (COS method and the oracle S=K=100, T=1 case).
* L. Andersen, "Simple and efficient simulation of the Heston stochastic volatility model",
  J. Comput. Finance 11(3), 1-42 (2008), doi:10.21314/JCF.2008.189.
* W. Feller, Ann. Math. 54(1), 173-182 (1951) (the ``2 kappa theta >= sigma^2`` boundary
  condition for the square-root process).

Units: ``t`` in years, variances in (annual vol)^2, ``r`` and ``q`` continuous rates.  Nothing
here looks ahead.
"""

from __future__ import annotations

import cmath
import math
import random
import warnings
from collections.abc import Sequence
from dataclasses import dataclass

from vietquant.derivatives.fourier import (
    CosGrid,
    Heston,
    _cos_put,
    cos_grid,
)
from vietquant.derivatives.pricing import Kind, implied_vol
from vietquant.numerics.optimize import levenberg_marquardt

__all__ = [
    "FellerDiagnostics",
    "HestonCalibration",
    "HestonGreeks",
    "HestonModel",
    "HestonPaths",
    "OptionQuote",
    "calibrate_heston",
    "feller_diagnostics",
    "heston_implied_vols",
    "heston_qe_paths",
]


@dataclass(frozen=True)
class FellerDiagnostics:
    """Feller condition ``2 kappa theta >= sigma^2`` for the variance process."""

    ratio: float  # 2 kappa theta / sigma^2
    satisfied: bool  # ratio >= 1: variance never hits zero
    half_life: float  # ln 2 / kappa, years


def feller_diagnostics(model: Heston) -> FellerDiagnostics:
    """Feller ratio ``2 kappa theta / sigma^2`` (``>= 1`` keeps ``v_t > 0``) and the half-life."""
    ratio = 2.0 * model.kappa * model.theta / model.sigma**2
    return FellerDiagnostics(ratio, ratio >= 1.0, math.log(2.0) / model.kappa)


@dataclass(frozen=True)
class HestonGreeks:
    """Price and sensitivities: ``delta = dV/dS``, ``gamma = d2V/dS2``, ``vega_v0 = dV/dv0``."""

    price: float
    delta: float
    gamma: float
    vega_v0: float


def _check_args(s: float, k: float, t: float) -> None:
    if not (math.isfinite(s) and s > 0.0):
        raise ValueError("s must be positive and finite")
    if not (math.isfinite(k) and k > 0.0):
        raise ValueError("strike must be positive and finite")
    if not (math.isfinite(t) and t > 0.0):
        raise ValueError("t must be positive and finite")


@dataclass(frozen=True)
class HestonModel(Heston):
    """:class:`~vietquant.derivatives.fourier.Heston` with pricing, Greeks and diagnostics."""

    def price(
        self,
        s: float,
        k: float,
        t: float,
        r: float = 0.0,
        q: float = 0.0,
        kind: Kind = "call",
        *,
        n: int = 256,
        L: float = 12.0,
    ) -> float:
        """European price by the COS method (see ``fourier.cos_grid`` for ``n`` and ``L``)."""
        return self.greeks(s, k, t, r, q, kind, n=n, L=L).price

    def greeks(
        self,
        s: float,
        k: float,
        t: float,
        r: float = 0.0,
        q: float = 0.0,
        kind: Kind = "call",
        *,
        n: int = 256,
        L: float = 12.0,
    ) -> HestonGreeks:
        """Price, delta, gamma and ``vega_v0 = dV/dv0`` from one COS grid.

        Delta and gamma are exact derivatives of the COS series in ``s``; ``vega_v0``
        multiplies each series term by the analytic ``D(u) = d ln cf / d v0``.  Multiply by
        ``2 sqrt(v0)`` for the sensitivity to the initial volatility.
        """
        if kind not in ("call", "put"):
            raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")
        _check_args(s, k, t)
        grid = cos_grid(self, t, r, q, n=n, L=L)
        disc = math.exp(-r * t)
        put, dput, gamma = _cos_put(grid, s, k, disc)
        dterms = [self.cf_dv0(u, t, r, q) * cmath.exp(-1j * u * grid.a) for u in grid.u]
        dterms[0] *= 0.5
        vega = _cos_put(grid, s, k, disc, terms=dterms)[0]
        if kind == "put":
            return HestonGreeks(put, dput, gamma, vega)
        fwd_q = s * math.exp(-q * t)
        return HestonGreeks(put + fwd_q - k * disc, dput + math.exp(-q * t), gamma, vega)

    @property
    def feller(self) -> FellerDiagnostics:
        """Feller diagnostics of these parameters."""
        return feller_diagnostics(self)


def _otm_prices(
    grid: CosGrid, s: float, strikes: Sequence[float], t: float, r: float, q: float
) -> list[tuple[float, Kind]]:
    """Out-of-the-money option price at each strike (put below the forward, call above)."""
    fwd = s * math.exp((r - q) * t)
    disc = math.exp(-r * t)
    out: list[tuple[float, Kind]] = []
    for k in strikes:
        put = _cos_put(grid, s, k, disc)[0]
        if k < fwd:
            out.append((put, "put"))
        else:
            out.append((put + s * math.exp(-q * t) - k * disc, "call"))
    return out


def heston_implied_vols(
    model: Heston,
    s: float,
    strikes: Sequence[float],
    maturities: Sequence[float],
    r: float = 0.0,
    q: float = 0.0,
    *,
    n: int = 256,
    L: float = 12.0,
) -> list[list[float]]:
    """Black-Scholes implied vols ``[maturity][strike]`` of a Heston model.

    Each strike uses its out-of-the-money option (put below the forward, call above) so the
    inversion keeps full relative precision; ``pricing.implied_vol`` does the inversion.  A
    deep out-of-the-money price at float resolution (a COS price at most
    ``1e-14 * max(s e^(-qt), k e^(-rt))`` below its bound 0) gives ``0.0``: its volatility is
    not identified.  Raises ``ValueError`` when a COS price falls further below the bound.
    """
    if not strikes or not maturities:
        raise ValueError("strikes and maturities must be non-empty")
    surface: list[list[float]] = []
    for k in strikes:
        _check_args(s, k, 1.0)
    for t in maturities:
        _check_args(s, strikes[0], t)
        grid = cos_grid(model, t, r, q, n=n, L=L)
        prices = _otm_prices(grid, s, strikes, t, r, q)
        surface.append(
            [
                implied_vol(p, s, k, t, r, q, kind)
                for (p, kind), k in zip(prices, strikes, strict=True)
            ]
        )
    return surface


# ------------------------------------------------------------------------------ calibration
@dataclass(frozen=True)
class OptionQuote:
    """One market quote: ``value`` is an implied vol (decimal) or a price, see ``target``."""

    strike: float
    maturity: float
    value: float
    kind: Kind = "call"
    weight: float = 1.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.strike) and self.strike > 0.0):
            raise ValueError("quote strike must be positive and finite")
        if not (math.isfinite(self.maturity) and self.maturity > 0.0):
            raise ValueError("quote maturity must be positive and finite")
        if not (math.isfinite(self.value) and self.value > 0.0):
            raise ValueError("quote value must be positive and finite")
        if self.kind not in ("call", "put"):
            raise ValueError(f"quote kind must be 'call' or 'put', got {self.kind!r}")
        if not (math.isfinite(self.weight) and self.weight > 0.0):
            raise ValueError("quote weight must be positive and finite")


@dataclass(frozen=True)
class HestonCalibration:
    """Result of :func:`calibrate_heston`; ``rmse`` is in the units of ``target``."""

    model: HestonModel
    rmse: float
    cost: float
    residuals: tuple[float, ...]
    iterations: int
    evaluations: int
    converged: bool
    message: str
    feller: FellerDiagnostics
    target: str


_DEFAULT_LOWER = (1e-6, 1e-2, 1e-6, 1e-2, -0.999)
_DEFAULT_UPPER = (4.0, 30.0, 4.0, 5.0, 0.999)


def _model_values(
    x: Sequence[float],
    groups: list[tuple[float, list[int]]],
    quotes: Sequence[OptionQuote],
    s: float,
    r: float,
    q: float,
    target: str,
    n: int,
    penalty: float,
) -> list[float]:
    model = Heston(*x)
    out = [0.0] * len(quotes)
    for t, idx in groups:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                grid = cos_grid(model, t, r, q, n=n, tol=1e-9)
        except ValueError:
            for i in idx:  # unpriceable trial point: penalty residual for this maturity
                out[i] = math.nan
            continue
        disc = math.exp(-r * t)
        fq = s * math.exp(-q * t)
        for i in idx:
            qt = quotes[i]
            put = _cos_put(grid, s, qt.strike, disc)[0]
            price = put if qt.kind == "put" else put + fq - qt.strike * disc
            if target == "price":
                out[i] = price
                continue
            try:
                out[i] = implied_vol(price, s, qt.strike, t, r, q, qt.kind)
            except ValueError:
                out[i] = math.nan  # replaced by the penalty residual below
    return [penalty if math.isnan(v) else v for v in out]


def calibrate_heston(
    quotes: Sequence[OptionQuote],
    s: float,
    r: float = 0.0,
    q: float = 0.0,
    *,
    target: str = "vol",
    x0: Sequence[float] | None = None,
    lower: Sequence[float] = _DEFAULT_LOWER,
    upper: Sequence[float] = _DEFAULT_UPPER,
    n: int = 256,
    max_iter: int = 100,
) -> HestonCalibration:
    """Fit ``(v0, kappa, theta, sigma, rho)`` to option quotes by Levenberg-Marquardt.

    ``quotes`` are :class:`OptionQuote` (at least five).  ``target="vol"`` treats ``value`` as
    a Black-Scholes implied volatility and minimises weighted vol differences;
    ``target="price"`` minimises weighted price differences (units of ``s``).  Each residual is
    ``weight * (model - market)``.  Parameters are boxed by ``lower``/``upper`` (the
    defaults keep ``rho`` inside ``(-1, 1)`` and every rate positive); the Jacobian is a
    central difference (relative step 1e-5), which stays well above COS noise (about 1e-11).
    One COS grid is built per distinct maturity.  Default start: ``v0`` and ``theta`` from the
    shortest and longest quote (vol targets, or prices inverted), ``kappa=2``, ``sigma=0.5``,
    ``rho=-0.5``.  For ``target="vol"`` a trial point whose price violates the Black-Scholes
    no-arbitrage bounds, or whose COS grid cannot be built (``ValueError``), has its model value
    replaced by ``10`` (``s`` for price targets) for those quotes, i.e. a large residual; this
    only occurs on rejected steps.
    Heston smiles are close to degenerate in ``(kappa, sigma)``: check ``rmse`` and
    ``feller``, and refit from several starts on real data.  Ex-post only: it fits the quotes
    it is given.
    """
    if target not in ("vol", "price"):
        raise ValueError("target must be 'vol' or 'price'")
    if len(quotes) < 5:
        raise ValueError("need at least five quotes to fit five parameters")
    if not (math.isfinite(s) and s > 0.0):
        raise ValueError("s must be positive and finite")
    by_t: dict[float, list[int]] = {}
    for i, qt in enumerate(quotes):
        by_t.setdefault(qt.maturity, []).append(i)
    groups = sorted(by_t.items())
    market = [qt.value for qt in quotes]
    if x0 is None:
        if target == "vol":
            vols = {t: [market[i] for i in idx] for t, idx in groups}
        else:
            vols = {}
            for t, idx in groups:
                vols[t] = []
                for i in idx:
                    try:
                        vols[t].append(
                            implied_vol(market[i], s, quotes[i].strike, t, r, q, quotes[i].kind)
                        )
                    except ValueError as exc:
                        raise ValueError(f"quote {i} price violates no-arbitrage bounds") from exc
        short = sorted(vols[groups[0][0]])
        long_ = sorted(vols[groups[-1][0]])
        x0 = (
            max(short[len(short) // 2] ** 2, 1e-4),
            2.0,
            max(long_[len(long_) // 2] ** 2, 1e-4),
            0.5,
            -0.5,
        )
    if len(x0) != 5 or len(lower) != 5 or len(upper) != 5:
        raise ValueError("x0, lower and upper need five entries")
    weights = [qt.weight for qt in quotes]
    penalty = 10.0 if target == "vol" else s

    def values(x: Sequence[float]) -> list[float]:
        return _model_values(x, groups, quotes, s, r, q, target, n, penalty)

    def residuals(x: list[float]) -> list[float]:
        return [w * (v - m) for w, v, m in zip(weights, values(x), market, strict=True)]

    def jac(x: list[float]) -> list[list[float]]:
        cols = []
        for j in range(5):
            h = 1e-5 * max(1.0, abs(x[j]))
            xp, xm = list(x), list(x)
            xp[j] = min(x[j] + h, upper[j])
            xm[j] = max(x[j] - h, lower[j])
            vp, vm = values(xp), values(xm)
            cols.append(
                [w * (a - b) / (xp[j] - xm[j]) for w, a, b in zip(weights, vp, vm, strict=True)]
            )
        return [[cols[j][i] for j in range(5)] for i in range(len(quotes))]

    res = levenberg_marquardt(
        residuals, list(x0), jac=jac, lower=lower, upper=upper, max_iter=max_iter
    )
    model = HestonModel(*res.x)
    rmse = math.sqrt(sum(e * e for e in res.residuals) / len(res.residuals))
    return HestonCalibration(
        model,
        rmse,
        res.cost,
        res.residuals,
        res.iterations,
        res.evaluations,
        res.converged,
        res.message,
        feller_diagnostics(model),
        target,
    )


# --------------------------------------------------------------------------------- QE Monte Carlo
@dataclass(frozen=True)
class HestonPaths:
    """Path-major simulation output; column 0 is the initial value, ``times[j]`` the date."""

    spot: list[list[float]]
    variance: list[list[float]]
    times: list[float]


def heston_qe_paths(
    model: Heston,
    s0: float,
    t: float,
    n_steps: int,
    n_paths: int,
    r: float = 0.0,
    q: float = 0.0,
    *,
    seed: int = 0,
    martingale_correction: bool = True,
    psi_c: float = 1.5,
) -> HestonPaths:
    """Andersen (2008) QE scheme for Heston spot and variance on ``n_steps`` equal steps to ``t``.

    Variance: moment-matched quadratic (``psi <= psi_c``) or exponential (``psi > psi_c``) draw
    from the exact conditional mean and variance of the CIR step.  Log-spot: central
    discretisation of the integrated variance (``gamma1 = gamma2 = 1/2``) with the correlated
    increment.  With ``martingale_correction`` the constant ``K0`` is replaced by
    ``-ln E[exp(A v')] - (K1 + K3/2) v`` so that ``E[S_{t+dt} | S_t] = S_t e^{(r-q) dt}``
    exactly for every step (Andersen eq. 20-24); this needs ``A < 1/(2a)`` (quadratic) or
    ``A < beta`` (exponential) and raises ``ValueError`` otherwise (shorten the step).  Seeded
    with ``random.Random(seed)``: equal inputs give equal paths.  ``psi_c`` is in ``[1, 2]``.
    """
    if not (math.isfinite(s0) and s0 > 0.0 and math.isfinite(t) and t > 0.0):
        raise ValueError("s0 and t must be positive and finite")
    if n_steps < 1 or n_paths < 1:
        raise ValueError("n_steps and n_paths must be at least 1")
    if not (1.0 <= psi_c <= 2.0):
        raise ValueError("psi_c must lie in [1, 2]")
    kappa, theta, sigma, rho = model.kappa, model.theta, model.sigma, model.rho
    dt = t / n_steps
    ekd = math.exp(-kappa * dt)
    c_a = sigma**2 * ekd * (1.0 - ekd) / kappa
    c_b = theta * sigma**2 * (1.0 - ekd) ** 2 / (2.0 * kappa)
    g = 0.5  # gamma1 = gamma2
    k0 = -rho * kappa * theta * dt / sigma
    k1 = g * dt * (kappa * rho / sigma - 0.5) - rho / sigma
    k2 = g * dt * (kappa * rho / sigma - 0.5) + rho / sigma
    k3 = g * dt * (1.0 - rho * rho)
    k4 = k3
    big_a = k2 + 0.5 * k4
    c_v = k1 + 0.5 * k3  # K0* = -ln M - (K1 + K3/2) v with the martingale correction
    rng = random.Random(seed)
    spots: list[list[float]] = []
    variances: list[list[float]] = []
    drift = (r - q) * dt
    for _ in range(n_paths):
        v = model.v0
        x = math.log(s0)
        sp = [s0]
        vp = [v]
        for _ in range(n_steps):
            m = theta + (v - theta) * ekd
            s2 = v * c_a + c_b
            psi = s2 / (m * m)
            kk0 = k0
            if psi <= psi_c:
                inv = 2.0 / psi
                b2 = inv - 1.0 + math.sqrt(inv) * math.sqrt(inv - 1.0)
                a = m / (1.0 + b2)
                v_new = a * (math.sqrt(b2) + rng.gauss(0.0, 1.0)) ** 2
                if martingale_correction:
                    if big_a >= 1.0 / (2.0 * a):
                        raise ValueError("martingale correction needs A < 1/(2a); shorten the step")
                    den = 1.0 - 2.0 * big_a * a
                    # E exp(A v') = exp(A a b^2 / (1 - 2 A a)) / sqrt(1 - 2 A a)
                    log_m = big_a * a * b2 / den - 0.5 * math.log(den)
                    kk0 = -log_m - c_v * v
            else:
                p = (psi - 1.0) / (psi + 1.0)
                beta = (1.0 - p) / m
                u = rng.random()
                v_new = 0.0 if u <= p else math.log((1.0 - p) / (1.0 - u)) / beta
                if martingale_correction:
                    if big_a >= beta:
                        raise ValueError("martingale correction needs A < beta; shorten the step")
                    log_m = math.log(p + beta * (1.0 - p) / (beta - big_a))
                    kk0 = -log_m - c_v * v
            x += (
                drift
                + kk0
                + k1 * v
                + k2 * v_new
                + math.sqrt(k3 * v + k4 * v_new) * rng.gauss(0.0, 1.0)
            )
            v = v_new
            sp.append(math.exp(x))
            vp.append(v)
        spots.append(sp)
        variances.append(vp)
    return HestonPaths(spots, variances, [dt * j for j in range(n_steps + 1)])
