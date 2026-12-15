"""Portfolio risk analytics (stdlib only).

Volatility and risk contributions from a covariance matrix, historical and parametric (normal)
VaR / CVaR, and a time-series factor risk model with factor/specific decomposition and stress
tests.  VaR/CVaR are reported as *positive losses* in return units of the input period.

Limits: parametric VaR assumes normal returns; historical VaR/CVaR use the sample as given
(no filtering, no weighting); the factor model is a plain OLS regression per asset (no
shrinkage, no cross-sectional estimation) and assumes the factor and specific returns are
uncorrelated, i.e. ``Σ = B F B' + diag(D)``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import NormalDist

from vietquant.analytics import conditional_value_at_risk, value_at_risk
from vietquant.numerics.linalg import (
    Matrix,
    check_covariance,
    cholesky,
    dot,
    matmul,
    matvec,
    solve,
    transpose,
)
from vietquant.numerics.linalg import (
    cho_solve as chol_solve,
)
from vietquant.numerics.linalg import (
    quad_form as quad,
)
from vietquant.portfolio.covariance import as_returns, sample_covariance

__all__ = [
    "FactorModel",
    "RiskDecomposition",
    "StressResult",
    "component_risk",
    "fit_factor_model",
    "historical_cvar",
    "historical_var",
    "marginal_risk",
    "parametric_cvar",
    "parametric_var",
    "portfolio_returns",
    "portfolio_variance",
    "portfolio_volatility",
    "risk_contributions",
]


def _weights(w: Sequence[float], n: int) -> list[float]:
    out = [float(v) for v in w]
    if len(out) != n or not all(math.isfinite(v) for v in out):
        raise ValueError(f"weights must be {n} finite numbers")
    return out


def portfolio_variance(weights: Sequence[float], cov: Sequence[Sequence[float]]) -> float:
    """``w'Σw``."""
    n = check_covariance(cov)
    return quad(cov, _weights(weights, n))


def portfolio_volatility(weights: Sequence[float], cov: Sequence[Sequence[float]]) -> float:
    """``sqrt(w'Σw)`` (per period)."""
    return math.sqrt(max(0.0, portfolio_variance(weights, cov)))


def marginal_risk(weights: Sequence[float], cov: Sequence[Sequence[float]]) -> list[float]:
    """``∂σ/∂w = Σw / σ``; zeros for a zero-risk portfolio."""
    n = check_covariance(cov)
    w = _weights(weights, n)
    sigma = math.sqrt(max(0.0, quad(cov, w)))
    if sigma == 0.0:
        return [0.0] * n
    return [v / sigma for v in matvec(cov, w)]


def component_risk(weights: Sequence[float], cov: Sequence[Sequence[float]]) -> list[float]:
    """``w_i · ∂σ/∂w_i``; the components sum to the portfolio volatility (Euler)."""
    w = _weights(weights, check_covariance(cov))
    return [a * b for a, b in zip(w, marginal_risk(w, cov), strict=True)]


def risk_contributions(weights: Sequence[float], cov: Sequence[Sequence[float]]) -> list[float]:
    """Fractional contributions ``component_i / σ`` (sum to 1; may be negative with hedges)."""
    comp = component_risk(weights, cov)
    sigma = sum(comp)
    if sigma == 0.0:
        raise ValueError("portfolio has zero risk: contributions are undefined")
    return [v / sigma for v in comp]


def portfolio_returns(weights: Sequence[float], returns: Sequence[Sequence[float]]) -> list[float]:
    """Per-period portfolio return ``Σ w_i r_ti`` (weights held constant)."""
    rows = [list(map(float, r)) for r in returns]
    if not rows:
        raise ValueError("returns must be nonempty")
    w = _weights(weights, len(rows[0]))
    if any(len(r) != len(w) for r in rows):
        raise ValueError("returns must be rectangular")
    return [dot(w, r) for r in rows]


def _level(level: float) -> float:
    if not (isinstance(level, int | float) and 0.5 <= level < 1.0):
        raise ValueError("level must satisfy 0.5 <= level < 1")
    return float(level)


def _returns(series: Sequence[float]) -> list[float]:
    out = [float(v) for v in series]
    if len(out) < 2 or not all(math.isfinite(v) for v in out):
        raise ValueError("need at least two finite returns")
    return out


def historical_var(series: Sequence[float], level: float = 0.95) -> float:
    """Empirical VaR: the ``ceil(level · T)``-th smallest loss (a loss, so ``-return``).

    The one library-wide definition, :func:`vietquant.analytics.value_at_risk`, which explains
    the quantile convention (not the interpolated type-7 quantile).
    """
    level = _level(level)
    return _defined(value_at_risk(_returns(series), level))


def historical_cvar(series: Sequence[float], level: float = 0.95) -> float:
    """Expected shortfall (Rockafellar–Uryasev): ``VaR + E[(L − VaR)+] / (1 − level)``.

    With ``level·T`` an integer this is the mean of the worst ``(1 − level)·T`` losses.  The one
    library-wide definition, :func:`vietquant.analytics.conditional_value_at_risk`.
    """
    level = _level(level)
    return _defined(conditional_value_at_risk(_returns(series), level))


def _defined(value: float | None) -> float:
    assert value is not None  # the series is non-empty
    return value


def parametric_var(
    weights: Sequence[float],
    cov: Sequence[Sequence[float]],
    *,
    mean: Sequence[float] | None = None,
    level: float = 0.95,
    horizon: float = 1.0,
) -> float:
    """Normal VaR ``z_α σ √h − μ h`` for ``r ~ N(μ, Σ)`` per period (``μ`` defaults to 0)."""
    level = _level(level)
    mu_p, sigma = _normal_params(weights, cov, mean, horizon)
    return NormalDist().inv_cdf(level) * sigma - mu_p


def parametric_cvar(
    weights: Sequence[float],
    cov: Sequence[Sequence[float]],
    *,
    mean: Sequence[float] | None = None,
    level: float = 0.95,
    horizon: float = 1.0,
) -> float:
    """Normal expected shortfall ``σ √h φ(z_α)/(1−α) − μ h``."""
    level = _level(level)
    mu_p, sigma = _normal_params(weights, cov, mean, horizon)
    nd = NormalDist()
    return sigma * nd.pdf(nd.inv_cdf(level)) / (1.0 - level) - mu_p


def _normal_params(
    weights: Sequence[float],
    cov: Sequence[Sequence[float]],
    mean: Sequence[float] | None,
    horizon: float,
) -> tuple[float, float]:
    if not (math.isfinite(horizon) and horizon > 0):
        raise ValueError("horizon must be positive and finite")
    n = check_covariance(cov)
    w = _weights(weights, n)
    mu = 0.0
    if mean is not None:
        mu = dot(w, _weights(mean, n)) * horizon
    return mu, portfolio_volatility(w, cov) * math.sqrt(horizon)


# ----------------------------------------------------------------------------------------
# Factor model
# ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RiskDecomposition:
    """Variance split ``total = factor + specific`` (per period, squared units).

    ``exposures`` are the portfolio's factor loadings ``B'w``; ``factor_contributions[k]`` is
    ``x_k (F x)_k`` and sums to ``factor_variance``; ``specific_contributions[i] = w_i² D_i``.
    """

    total_variance: float
    factor_variance: float
    specific_variance: float
    exposures: Mapping[str, float]
    factor_contributions: Mapping[str, float]
    specific_contributions: Mapping[str, float]

    @property
    def factor_share(self) -> float:
        return self.factor_variance / self.total_variance if self.total_variance else 0.0


@dataclass(frozen=True)
class StressResult:
    """Factor-shock stress: ``portfolio_return = x·shock``; ``asset_returns = B shock``."""

    portfolio_return: float
    asset_returns: Mapping[str, float]
    factor_moves: Mapping[str, float]


@dataclass(frozen=True)
class FactorModel:
    """``r_i = α_i + Σ_k B_ik f_k + ε_i`` with ``Var f = F`` and ``Var ε_i = D_i``."""

    assets: tuple[str, ...]
    factors: tuple[str, ...]
    alpha: tuple[float, ...]
    exposures: tuple[tuple[float, ...], ...]  # n × k
    factor_cov: tuple[tuple[float, ...], ...]  # k × k
    specific_var: tuple[float, ...]
    r_squared: tuple[float, ...]
    n_obs: int

    def covariance(self) -> Matrix:
        """Model covariance ``B F B' + diag(D)``."""
        b = [list(r) for r in self.exposures]
        bf = matmul(b, [list(r) for r in self.factor_cov])
        cov = matmul(bf, transpose(b))
        for i, d in enumerate(self.specific_var):
            cov[i][i] += d
        return cov

    def _x(self, weights: Sequence[float]) -> list[float]:
        w = _weights(weights, len(self.assets))
        return [
            sum(w[i] * self.exposures[i][k] for i in range(len(w)))
            for k in range(len(self.factors))
        ]

    def decompose(self, weights: Sequence[float]) -> RiskDecomposition:
        """Split portfolio variance into factor and specific parts."""
        w = _weights(weights, len(self.assets))
        x = self._x(w)
        fx = matvec([list(r) for r in self.factor_cov], x)
        contrib = {f: x[k] * fx[k] for k, f in enumerate(self.factors)}
        spec = {a: w[i] ** 2 * self.specific_var[i] for i, a in enumerate(self.assets)}
        fvar, svar = math.fsum(contrib.values()), math.fsum(spec.values())
        return RiskDecomposition(
            fvar + svar, fvar, svar, dict(zip(self.factors, x, strict=True)), contrib, spec
        )

    def stress(
        self,
        weights: Sequence[float],
        shocks: Mapping[str, float],
        *,
        conditional: bool = False,
    ) -> StressResult:
        """Apply factor return shocks (unlisted factors move 0).

        ``conditional=True`` additionally moves the unshocked factors to their Gaussian
        conditional mean given the shocked ones, ``F_us F_ss⁻¹ s``, so correlated factors co-move.
        Specific returns are assumed 0.  Alphas are not included.
        """
        unknown = sorted(set(shocks) - set(self.factors))
        if unknown:
            raise ValueError(f"unknown factors in shocks: {', '.join(unknown)}")
        if not shocks:
            raise ValueError("shocks must name at least one factor")
        if not all(math.isfinite(v) for v in shocks.values()):
            raise ValueError("shocks must be finite")
        k = len(self.factors)
        move = [float(shocks.get(f, 0.0)) for f in self.factors]
        if conditional:
            hit = [i for i, f in enumerate(self.factors) if f in shocks]
            rest = [i for i in range(k) if i not in hit]
            if rest:
                f = self.factor_cov
                f_ss = [[f[i][j] for j in hit] for i in hit]
                z = solve(f_ss, [move[i] for i in hit])
                for r in rest:
                    move[r] = sum(f[r][j] * z[p] for p, j in enumerate(hit))
        w = _weights(weights, len(self.assets))
        asset = [dot(self.exposures[i], move) for i in range(len(w))]
        return StressResult(
            dot(w, asset),
            dict(zip(self.assets, asset, strict=True)),
            dict(zip(self.factors, move, strict=True)),
        )


def fit_factor_model(
    asset_returns: object,
    factor_returns: object,
    *,
    intercept: bool = True,
) -> FactorModel:
    """Time-series OLS of every asset on the factors.

    ``asset_returns`` / ``factor_returns``: anything :func:`~vietquant.portfolio.covariance.
    as_returns` accepts (Table, column mapping or row matrix), same number of rows.  Exposures
    come from the normal equations via Cholesky on the shared design (``ValueError`` for collinear
    factors).  ``F`` is the unbiased factor sample covariance, ``D_i = SSR_i / (T − k − 1)``
    (``T − k`` without intercept).
    """
    a_names, a_rows = as_returns(asset_returns)  # type: ignore[arg-type]
    f_names, f_rows = as_returns(factor_returns)  # type: ignore[arg-type]
    t, n, k = len(a_rows), len(a_names), len(f_names)
    if len(f_rows) != t:
        raise ValueError(f"asset and factor returns differ in length ({t} vs {len(f_rows)})")
    p = k + (1 if intercept else 0)
    if t <= p:
        raise ValueError(f"need more than {p} observations for {k} factors, got {t}")
    design = [([1.0] if intercept else []) + r for r in f_rows]
    xtx = [[sum(design[s][i] * design[s][j] for s in range(t)) for j in range(p)] for i in range(p)]
    try:
        lower = cholesky(xtx)
    except ValueError:
        raise ValueError("factor returns are collinear (or constant)") from None
    off = 1 if intercept else 0
    alpha: list[float] = []
    exposures: list[tuple[float, ...]] = []
    spec: list[float] = []
    r2: list[float] = []
    for i in range(n):
        y = [a_rows[s][i] for s in range(t)]
        xty = [sum(design[s][j] * y[s] for s in range(t)) for j in range(p)]
        beta = chol_solve(lower, xty)
        resid = [y[s] - dot(design[s], beta) for s in range(t)]
        ssr = math.fsum(v * v for v in resid)
        mean_y = math.fsum(y) / t
        sst = math.fsum((v - mean_y) ** 2 for v in y)
        alpha.append(beta[0] if intercept else 0.0)
        exposures.append(tuple(beta[off:]))
        spec.append(max(0.0, ssr) / (t - p))
        r2.append(1.0 - ssr / sst if sst > 0 else 0.0)
    fcov = sample_covariance(f_rows)
    return FactorModel(
        a_names,
        f_names,
        tuple(alpha),
        tuple(exposures),
        tuple(tuple(r) for r in fcov),
        tuple(spec),
        tuple(r2),
        t,
    )
