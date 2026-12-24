"""Portfolio credit risk: Vasicek one-factor model, Basel IRB capital, copula loss simulation.

Model: obligor ``i`` defaults when its standardised asset return falls below a threshold,

    X_i = sqrt(rho) Z + sqrt(1 - rho) e_i <= N^-1(PD_i),

with one systematic factor ``Z`` and independent ``e_i``, all standard normal.  A high ``Z``
is a good state.  Given ``Z = z`` defaults are independent with probability

    p(z) = N((N^-1(PD) - sqrt(rho) z) / sqrt(1 - rho)).

For a large pool of equal small loans (the asymptotic single risk factor model, ASRF) the
fraction of the pool that defaults, ``L``, equals ``p(Z)``, which gives

    P(L <= x)  = N((sqrt(1 - rho) N^-1(x) - N^-1(PD)) / sqrt(rho))
    q_alpha    = N((N^-1(PD) + sqrt(rho) N^-1(alpha)) / sqrt(1 - rho))
    E[L] = PD,     Var[L] = N2(N^-1(PD), N^-1(PD); rho) - PD^2.

The Basel IRB capital requirement for corporate, sovereign and bank exposures is the 99.9%
quantile minus the expected loss, times a maturity adjustment:

    R = 0.12 w + 0.24 (1 - w),   w = (1 - exp(-50 PD)) / (1 - exp(-50))
    b = (0.11852 - 0.05478 ln(PD))^2
    K = LGD (q_0.999(PD, R) - PD) (1 + (M - 2.5) b) / (1 - 1.5 b),   RW = 12.5 K.

* :func:`vasicek_conditional_pd` -- ``p(z)``.
* :func:`vasicek_loss_cdf`, :func:`vasicek_loss_pdf`, :func:`vasicek_loss_quantile` --
  distribution of the large-pool default fraction.
* :func:`vasicek_loss_std` -- standard deviation of the large-pool default fraction.
* :func:`asrf_expected_loss` -- ``exposure * PD * LGD``.
* :func:`asrf_unexpected_loss` -- ``exposure * LGD * (q_alpha - PD)``.
* :func:`basel_corporate_correlation` -- the supervisory asset correlation ``R``.
* :func:`basel_maturity_adjustment` -- the slope ``b``.
* :func:`basel_irb_capital` -- ``K`` and the risk weight, as an :class:`IRBCapital`.
* :func:`joint_default_probability` -- probability that two obligors both default.
* :func:`default_correlation` -- correlation of the two default indicators.
* :func:`simulate_portfolio_loss` -- seeded Monte Carlo loss distribution of a heterogeneous
  portfolio under a Gaussian or Student-t one-factor copula, as a
  :class:`PortfolioLossResult`.

Units and conventions: ``pd`` is a default probability over the horizon (one year for Basel),
as a decimal strictly between 0 and 1; ``lgd`` is loss given default as a fraction of
exposure; ``rho`` is the asset correlation (the square of the factor loading); losses are
positive numbers; ``maturity`` in :func:`basel_irb_capital` is the effective maturity ``M``
in years.

References:
    Vasicek, O. A. (2002), "The distribution of loan portfolio value", Risk magazine.
    Gordy, M. B. (2003), "A risk-factor model foundation for ratings-based bank capital
    rules", Journal of Financial Intermediation 12(3), 199-232,
    doi:10.1016/S1042-9573(03)00040-8.
    Basel Committee on Banking Supervision (2005), "An Explanatory Note on the Basel II IRB
    Risk Weight Functions", July 2005,
    https://www.bis.org/publications/explanatory-note-basel-ii-irb-risk-weight-functions.pdf
    (read for this module: the capital requirement ``K``, the maturity adjustment ``b(PD)``,
    the corporate correlation ``R`` with the firm-size term, and ``RWA = 12.5 K EAD``).
    Basel Committee on Banking Supervision, Basel Framework, CRE31 "IRB approach: risk weight
    functions", https://www.bis.org/basel_framework/chapter/CRE/31.htm (read: CRE31.4-31.5
    introduce the corporate, sovereign and bank formula, which the page shows as an image,
    and CRE31.8 gives the firm-size adjustment ``0.04 (1 - (S - 5) / 45)`` with sales below
    EUR 5 million treated as EUR 5 million), and CRE99 "Application guidance",
    https://www.bis.org/basel_framework/chapter/CRE/99.htm (read: CRE99.2-99.3 and Table 1,
    illustrative IRB risk weights, used in the tests).
    Li, D. X. (2000), "On default correlation: a copula function approach", Journal of Fixed
    Income 9(4), 43-54, doi:10.3905/jfi.2000.319253.
    Frey, R. and McNeil, A. J. (2003), "Dependent defaults in models of portfolio credit
    risk", Journal of Risk (the t copula).

Not covered: a granularity adjustment (left out because it was not validated here), multi-factor
models, rating migration, stochastic or correlated LGD, CDO tranche pricing, any regulatory
floor on PD or LGD, and the retail and specialised-lending risk-weight functions.  The
outputs are model quantities, not a regulatory capital calculation for any bank.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from vietquant.numerics import normal_cdf, normal_ppf
from vietquant.stats._validate import finite_series, int_at_least, open_unit, same_length
from vietquant.stats.copulas import bvn_cdf, t_ppf

__all__ = [
    "IRBCapital",
    "PortfolioLossResult",
    "asrf_expected_loss",
    "asrf_unexpected_loss",
    "basel_corporate_correlation",
    "basel_irb_capital",
    "basel_maturity_adjustment",
    "default_correlation",
    "joint_default_probability",
    "simulate_portfolio_loss",
    "vasicek_conditional_pd",
    "vasicek_loss_cdf",
    "vasicek_loss_pdf",
    "vasicek_loss_quantile",
    "vasicek_loss_std",
]

_SQRT2 = math.sqrt(2.0)
_MIN_IRB_PD = 1.0e-5  # numerical limit of basel_irb_capital, see its docstring


@dataclass(frozen=True, slots=True)
class IRBCapital:
    """Basel IRB capital for one corporate exposure.

    Attributes:
        correlation: Supervisory asset correlation ``R``.
        maturity_adjustment: The slope ``b`` of the maturity adjustment.
        capital_requirement: ``K``, unexpected loss per unit of exposure at default.
        risk_weight: ``12.5 * K * scaling_factor`` (``1.0`` means 100%).
        expected_loss: ``PD * LGD`` per unit of exposure at default.
    """

    correlation: float
    maturity_adjustment: float
    capital_requirement: float
    risk_weight: float
    expected_loss: float


@dataclass(frozen=True, slots=True)
class PortfolioLossResult:
    """Monte Carlo loss distribution summary.

    Attributes:
        expected_loss: Mean simulated loss.
        expected_loss_stderr: Standard error of ``expected_loss``.
        loss_std: Sample standard deviation of the simulated losses.
        levels: Confidence levels of the tail measures.
        var: Value at risk (the loss quantile) at each level.
        var_stderr: Standard error of each quantile, from order statistics.
        expected_shortfall: Expected shortfall (mean loss beyond the quantile) at each level.
        expected_shortfall_stderr: Standard error of each expected shortfall.
        n_sims: Number of simulated scenarios.
    """

    expected_loss: float
    expected_loss_stderr: float
    loss_std: float
    levels: tuple[float, ...]
    var: tuple[float, ...]
    var_stderr: tuple[float, ...]
    expected_shortfall: tuple[float, ...]
    expected_shortfall_stderr: tuple[float, ...]
    n_sims: int


def _check_finite(**values: float) -> None:
    for name, value in values.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
        ):
            raise ValueError(f"{name} must be a finite number")


def _check_lgd(lgd: float) -> None:
    _check_finite(lgd=lgd)
    if not 0.0 <= lgd <= 1.0:
        raise ValueError("lgd must lie in [0, 1]")


def _check_exposure(exposure: float) -> None:
    _check_finite(exposure=exposure)
    if exposure < 0.0:
        raise ValueError("exposure must be non-negative")


# ---------------------------------------------------------------------------- Vasicek / ASRF
def vasicek_conditional_pd(pd: float, rho: float, factor: float) -> float:
    """Default probability given the systematic factor ``Z = factor``.

    ``N((N^-1(pd) - sqrt(rho) factor) / sqrt(1 - rho))``; a negative factor is a bad state.
    """
    _check_finite(factor=factor)
    open_unit(pd, "pd")
    open_unit(rho, "rho")
    return normal_cdf((normal_ppf(pd) - math.sqrt(rho) * factor) / math.sqrt(1.0 - rho))


def vasicek_loss_cdf(x: float, pd: float, rho: float) -> float:
    """``P(L <= x)`` for the default fraction ``L`` of a large homogeneous pool.

    Returns 0 for ``x <= 0`` and 1 for ``x >= 1``.
    """
    _check_finite(x=x)
    open_unit(pd, "pd")
    open_unit(rho, "rho")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return normal_cdf((math.sqrt(1.0 - rho) * normal_ppf(x) - normal_ppf(pd)) / math.sqrt(rho))


def vasicek_loss_pdf(x: float, pd: float, rho: float) -> float:
    """Density of the large-pool default fraction at ``0 < x < 1``.

    ``sqrt((1 - rho) / rho) exp(-(sqrt(1 - rho) N^-1(x) - N^-1(pd))^2 / (2 rho)
    + N^-1(x)^2 / 2)``.
    """
    open_unit(x, "x")
    open_unit(pd, "pd")
    open_unit(rho, "rho")
    y = normal_ppf(x)
    u = (math.sqrt(1.0 - rho) * y - normal_ppf(pd)) / math.sqrt(rho)
    return math.sqrt((1.0 - rho) / rho) * math.exp(0.5 * y * y - 0.5 * u * u)


def vasicek_loss_quantile(alpha: float, pd: float, rho: float) -> float:
    """``alpha``-quantile of the large-pool default fraction.

    ``N((N^-1(pd) + sqrt(rho) N^-1(alpha)) / sqrt(1 - rho))``.
    """
    open_unit(alpha, "alpha")
    open_unit(pd, "pd")
    open_unit(rho, "rho")
    return normal_cdf((normal_ppf(pd) + math.sqrt(rho) * normal_ppf(alpha)) / math.sqrt(1.0 - rho))


def vasicek_loss_std(pd: float, rho: float) -> float:
    """Standard deviation of the large-pool default fraction.

    ``sqrt(N2(c, c; rho) - pd^2)`` with ``c = N^-1(pd)`` and ``N2`` the bivariate normal CDF.
    """
    open_unit(pd, "pd")
    open_unit(rho, "rho")
    c = normal_ppf(pd)
    return math.sqrt(max(0.0, bvn_cdf(c, c, rho) - pd * pd))


def asrf_expected_loss(pd: float, lgd: float, exposure: float = 1.0) -> float:
    """Expected loss ``exposure * pd * lgd``."""
    open_unit(pd, "pd")
    _check_lgd(lgd)
    _check_exposure(exposure)
    return exposure * pd * lgd


def asrf_unexpected_loss(
    pd: float, rho: float, lgd: float, *, confidence: float = 0.999, exposure: float = 1.0
) -> float:
    """Unexpected loss ``exposure * lgd * (q_confidence - pd)`` of a large homogeneous pool.

    The loss quantile at ``confidence`` minus the expected loss.  It is zero or negative when
    ``confidence`` is below the probability that the loss is under its mean.
    """
    _check_lgd(lgd)
    _check_exposure(exposure)
    return exposure * lgd * (vasicek_loss_quantile(confidence, pd, rho) - pd)


# ----------------------------------------------------------------------------------- Basel
def basel_corporate_correlation(pd: float, *, sme_sales: float | None = None) -> float:
    """Supervisory asset correlation for corporate, sovereign and bank exposures.

    ``R = 0.12 w + 0.24 (1 - w)`` with ``w = (1 - exp(-50 pd)) / (1 - exp(-50))``: 24% for the
    best credits, falling to 12%.  With ``sme_sales`` (annual sales in EUR million) the
    firm-size adjustment ``-0.04 (1 - (S - 5) / 45)`` is applied, with ``S`` clipped to
    ``[5, 50]`` (Basel Framework CRE31.8; BCBS 2005 explanatory note).
    """
    open_unit(pd, "pd")
    w = -math.expm1(-50.0 * pd) / -math.expm1(-50.0)
    corr = 0.12 * w + 0.24 * (1.0 - w)
    if sme_sales is not None:
        _check_finite(sme_sales=sme_sales)
        if sme_sales < 0.0:
            raise ValueError("sme_sales must be non-negative")
        size = min(max(sme_sales, 5.0), 50.0)
        corr -= 0.04 * (1.0 - (size - 5.0) / 45.0)
    return corr


def basel_maturity_adjustment(pd: float) -> float:
    """Maturity-adjustment slope ``b = (0.11852 - 0.05478 ln(pd))^2``."""
    open_unit(pd, "pd")
    return (0.11852 - 0.05478 * math.log(pd)) ** 2


def basel_irb_capital(
    pd: float,
    lgd: float,
    maturity: float = 2.5,
    *,
    sme_sales: float | None = None,
    confidence: float = 0.999,
    scaling_factor: float = 1.0,
) -> IRBCapital:
    """Basel IRB capital requirement for a corporate, sovereign or bank exposure.

        K  = lgd (q_confidence(pd, R) - pd) (1 + (maturity - 2.5) b) / (1 - 1.5 b)
        RW = 12.5 K scaling_factor

    ``K`` is per unit of exposure at default; risk-weighted assets are ``RW * EAD``.  The
    published formula uses ``confidence = 0.999``.  ``scaling_factor`` is an optional
    multiplier on the risk weight and defaults to 1.  No regulatory floor on PD or LGD is
    applied: pass floored inputs.

    Limit of this implementation: ``pd`` must be at least 1e-5.  The denominator
    ``1 - 1.5 b`` falls as ``pd`` falls and is zero at ``pd = 2.927e-6``, where the formula has
    a pole and beyond which it turns negative.  Already below about 1e-5 the risk weight rises
    as ``pd`` falls (its minimum over ``pd`` lies between 7e-6 and 1e-5 for maturities of 1.5
    to 5 years).  The bound 1e-5 is a numerical limit chosen here, not a regulatory floor.

    Args:
        pd: One-year probability of default, at least 1e-5.
        lgd: Loss given default as a fraction of exposure.
        maturity: Effective maturity ``M`` in years; this function accepts 1 to 5.
        sme_sales: Annual sales in EUR million for the SME firm-size adjustment, or ``None``.
        confidence: Quantile of the systematic factor.
        scaling_factor: Multiplier applied to the risk weight only.
    """
    open_unit(pd, "pd")
    if pd < _MIN_IRB_PD:
        raise ValueError(
            f"pd must be at least {_MIN_IRB_PD:g}: the maturity adjustment 1 / (1 - 1.5 b) has "
            "a pole at pd = 2.927e-6 and the risk weight is not increasing in pd below this limit"
        )
    _check_lgd(lgd)
    _check_finite(maturity=maturity, scaling_factor=scaling_factor)
    if not 1.0 <= maturity <= 5.0:
        raise ValueError("maturity must lie in [1, 5] years")
    if scaling_factor <= 0.0:
        raise ValueError("scaling_factor must be positive")
    open_unit(confidence, "confidence")
    corr = basel_corporate_correlation(pd, sme_sales=sme_sales)
    b = basel_maturity_adjustment(pd)
    unexpected = lgd * (vasicek_loss_quantile(confidence, pd, corr) - pd)
    capital = unexpected * (1.0 + (maturity - 2.5) * b) / (1.0 - 1.5 * b)
    return IRBCapital(
        correlation=corr,
        maturity_adjustment=b,
        capital_requirement=capital,
        risk_weight=12.5 * capital * scaling_factor,
        expected_loss=pd * lgd,
    )


# --------------------------------------------------------------------- pairwise dependence
def _check_corr(rho: float) -> None:
    _check_finite(rho=rho)
    if not -1.0 <= rho <= 1.0:
        raise ValueError("rho must lie in [-1, 1]")


def joint_default_probability(pd1: float, pd2: float, rho: float) -> float:
    """Probability that both obligors default: ``N2(N^-1(pd1), N^-1(pd2); rho)``.

    ``rho`` is the correlation of the two asset returns (Gaussian copula).  ``rho = 0`` gives
    ``pd1 * pd2`` and ``rho = 1`` gives ``min(pd1, pd2)``.
    """
    open_unit(pd1, "pd1")
    open_unit(pd2, "pd2")
    _check_corr(rho)
    return bvn_cdf(normal_ppf(pd1), normal_ppf(pd2), rho)


def default_correlation(pd1: float, pd2: float, rho: float) -> float:
    """Correlation of the two default indicators implied by asset correlation ``rho``.

    ``(P(both default) - pd1 pd2) / sqrt(pd1 (1 - pd1) pd2 (1 - pd2))``.  It is much smaller
    than ``rho`` for low default probabilities.
    """
    joint = joint_default_probability(pd1, pd2, rho)
    return (joint - pd1 * pd2) / math.sqrt(pd1 * (1.0 - pd1) * pd2 * (1.0 - pd2))


# ------------------------------------------------------------------------------ Monte Carlo
def simulate_portfolio_loss(
    exposures: Sequence[float],
    pds: Sequence[float],
    lgds: Sequence[float],
    loadings: Sequence[float],
    *,
    n_sims: int = 10_000,
    levels: Sequence[float] = (0.95, 0.99),
    copula: Literal["gaussian", "t"] = "gaussian",
    dof: float | None = None,
    seed: int = 0,
) -> PortfolioLossResult:
    """Monte Carlo loss distribution of a portfolio under a one-factor copula.

    Name ``i`` has latent variable ``X_i = a_i Z + sqrt(1 - a_i^2) e_i`` with loading ``a_i``
    (asset correlation between names ``i`` and ``j`` is ``a_i a_j``).  Gaussian copula: default
    when ``X_i <= N^-1(pd_i)``.  Student-t copula: default when
    ``sqrt(dof / W) X_i <= t_dof^-1(pd_i)`` with one ``W ~ chi2(dof)`` shared by all names in a
    scenario, which adds tail dependence.  The loss of a scenario is
    ``sum_i exposure_i lgd_i 1{default_i}``.  Given ``Z`` (and ``W``) each default is drawn
    from its conditional probability, so one uniform is used per name and scenario.

    Tail measures: VaR is the order statistic of rank ``ceil(n_sims * level)``; expected
    shortfall is ``VaR + mean(max(L - VaR, 0)) / (1 - level)``.  Standard errors: the mean
    uses the sample standard deviation; VaR uses half the distance between the order
    statistics one binomial standard deviation ``sqrt(n level (1 - level))`` either side of
    the rank; expected shortfall uses the standard deviation of ``max(L - VaR, 0)`` with the
    quantile held fixed.  The tail standard errors are rough when few scenarios lie beyond
    the quantile.

    Args:
        exposures: Exposure at default per name (non-negative).
        pds: Default probability per name, strictly between 0 and 1.
        lgds: Loss given default per name, in ``[0, 1]``.
        loadings: Factor loading ``a_i`` per name, strictly between -1 and 1.
        n_sims: Number of scenarios (at least 2).
        levels: Confidence levels for VaR and expected shortfall.
        copula: ``"gaussian"`` or ``"t"``.
        dof: Degrees of freedom of the t copula (required for ``"t"``, more than 0).
        seed: Seed of ``random.Random``; equal inputs give equal outputs.
    """
    ead = finite_series(exposures, "exposures")
    pd_list = finite_series(pds, "pds")
    lgd_list = finite_series(lgds, "lgds")
    load = finite_series(loadings, "loadings")
    same_length(exposures=ead, pds=pd_list, lgds=lgd_list, loadings=load)
    if min(ead) < 0.0:
        raise ValueError("exposures must be non-negative")
    if not all(0.0 < p < 1.0 for p in pd_list):
        raise ValueError("pds must be strictly between 0 and 1")
    if not all(0.0 <= x <= 1.0 for x in lgd_list):
        raise ValueError("lgds must lie in [0, 1]")
    if not all(-1.0 < a < 1.0 for a in load):
        raise ValueError("loadings must be strictly between -1 and 1")
    int_at_least(n_sims, "n_sims", 2)
    level_list = finite_series(levels, "levels")
    for level in level_list:
        open_unit(level, "levels")
    if copula not in ("gaussian", "t"):
        raise ValueError("copula must be 'gaussian' or 't'")
    t_dof = 0.0  # stays 0 for the gaussian copula
    if copula == "t":
        if dof is None or isinstance(dof, bool) or not math.isfinite(dof) or dof <= 0.0:
            raise ValueError("dof must be a positive number for the t copula")
        t_dof = dof
        thresholds = [t_ppf(p, t_dof) for p in pd_list]
    else:
        if dof is not None:
            raise ValueError("dof must be None for the gaussian copula")
        thresholds = [normal_ppf(p) for p in pd_list]

    # conditional PD = 0.5 erfc(-(c w - a z) / (s sqrt(2))): fold the constants per name
    names = []
    for c, a, e, g in zip(thresholds, load, ead, lgd_list, strict=True):
        scale = 1.0 / (math.sqrt(1.0 - a * a) * _SQRT2)
        names.append((c * scale, a * scale, e * g))
    rng = random.Random(seed)
    uniform, gauss, erfc = rng.random, rng.gauss, math.erfc
    is_t = copula == "t"
    half_dof = 0.5 * t_dof
    losses: list[float] = []
    for _ in range(n_sims):
        z = gauss(0.0, 1.0)
        w = math.sqrt(rng.gammavariate(half_dof, 2.0) / t_dof) if is_t else 1.0
        loss = 0.0
        for c_scaled, a_scaled, amount in names:
            if uniform() < 0.5 * erfc(a_scaled * z - c_scaled * w):
                loss += amount
        losses.append(loss)

    n = n_sims
    mean = math.fsum(losses) / n
    std = math.sqrt(math.fsum((x - mean) ** 2 for x in losses) / (n - 1))
    losses.sort()
    var: list[float] = []
    var_se: list[float] = []
    es: list[float] = []
    es_se: list[float] = []
    for level in level_list:
        rank = min(n, max(1, math.ceil(n * level - 1e-9)))
        q = losses[rank - 1]
        band = math.sqrt(n * level * (1.0 - level))
        lo = min(n, max(1, math.floor(rank - band)))
        hi = min(n, max(1, math.ceil(rank + band)))
        excess = [x - q for x in losses[rank:]]  # zero below the quantile
        tail_mean = math.fsum(excess) / n
        tail_var = max(0.0, math.fsum(x * x for x in excess) / n - tail_mean * tail_mean)
        var.append(q)
        var_se.append(0.5 * (losses[hi - 1] - losses[lo - 1]))
        es.append(q + tail_mean / (1.0 - level))
        es_se.append(math.sqrt(tail_var / n) / (1.0 - level))
    return PortfolioLossResult(
        expected_loss=mean,
        expected_loss_stderr=std / math.sqrt(n),
        loss_std=std,
        levels=tuple(level_list),
        var=tuple(var),
        var_stderr=tuple(var_se),
        expected_shortfall=tuple(es),
        expected_shortfall_stderr=tuple(es_se),
        n_sims=n,
    )
