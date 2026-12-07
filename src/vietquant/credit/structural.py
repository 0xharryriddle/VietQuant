"""Structural credit models: Merton (1974), KMV-style asset volatility, Black-Cox first passage.

Model: the firm's asset value follows ``dV = mu V dt + sigma V dW`` and the firm has one
zero-coupon debt of face value ``F`` due at ``T``.  Equity is a European call on the assets,

    E = V N(d1) - F exp(-r T) N(d2),         D = V - E,
    d1 = (ln(V / F) + (r + sigma^2 / 2) T) / (sigma sqrt(T)),   d2 = d1 - sigma sqrt(T),

and the firm defaults at ``T`` when ``V_T < F``.  With drift ``m`` (``r`` under the pricing
measure, ``mu`` under the physical measure) the distance to default and default probability are

    DD = (ln(V / F) + (m - sigma^2 / 2) T) / (sigma sqrt(T)),   PD = N(-DD).

Equity volatility follows from Ito's lemma: ``sigma_E E = N(d1) sigma V``.

* :func:`merton_equity` -- equity value (a Black-Scholes call on the assets).
* :func:`merton_debt` -- debt value ``V - E``.
* :func:`merton_credit_spread` -- continuously compounded yield of the debt minus ``rate``.
* :func:`distance_to_default` -- ``DD`` for a given drift.
* :func:`merton_default_probability` -- ``N(-DD)``; pass ``drift=rate`` for the risk-neutral
  probability and ``drift=mu`` for the physical one.
* :func:`merton_solve` -- asset value and asset volatility from equity value and equity
  volatility (the two-equation system), as a :class:`MertonSolution`.
* :func:`kmv_asset_volatility` -- iterative estimate of asset volatility and drift from an
  equity value series (Vassalou and Xing 2004; Bharath and Shumway 2008), as a
  :class:`KMVResult`.
* :func:`naive_distance_to_default` -- the Bharath-Shumway (2008) naive distance to default,
  which needs no solver, as a :class:`NaiveDD`.
* :func:`black_cox_default_probability` -- probability that the assets touch a flat barrier
  before ``T`` (Black and Cox 1976 with a constant barrier), optionally also counting
  ``V_T < debt_face`` as default.

Units and conventions: ``maturity`` is in years; ``rate`` and ``drift`` are continuously
compounded annual decimals; volatilities are annualised decimals; asset, equity and debt values
share one currency unit.  The firm pays no dividends or coupons.

References:
    Merton, R. C. (1974), "On the pricing of corporate debt: the risk structure of interest
    rates", Journal of Finance 29(2), 449-470, doi:10.1111/j.1540-6261.1974.tb03058.x.
    Black, F. and Cox, J. C. (1976), "Valuing corporate securities: some effects of bond
    indenture provisions", Journal of Finance 31(2), 351-367,
    doi:10.1111/j.1540-6261.1976.tb01891.x.
    Vassalou, M. and Xing, Y. (2004), "Default risk in equity returns", Journal of Finance
    59(2), 831-868, doi:10.1111/j.1540-6261.2004.00650.x.
    Bharath, S. T. and Shumway, T. (2008), "Forecasting default with the Merton distance to
    default model", Review of Financial Studies 21(3), 1339-1369, doi:10.1093/rfs/hhn044.
    Hull, J. C., Options, Futures, and Other Derivatives, Pearson (the Merton-model example
    with equity 3, volatility 80%, debt 10 and a 5% rate used in the tests; edition and section
    not checked against the text).

Not covered: coupon debt, several debt classes, stochastic interest rates, time-dependent or
discounted barriers, jumps in asset value, and any mapping from distance to default to an
empirical default frequency (the proprietary part of Moody's KMV).  The outputs are model
quantities, not credit ratings.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from vietquant.derivatives.pricing import bs_price
from vietquant.numerics import RootError, brentq, normal_cdf
from vietquant.stats._validate import finite_series, int_at_least

__all__ = [
    "KMVResult",
    "MertonSolution",
    "NaiveDD",
    "black_cox_default_probability",
    "distance_to_default",
    "kmv_asset_volatility",
    "merton_credit_spread",
    "merton_debt",
    "merton_default_probability",
    "merton_equity",
    "merton_solve",
    "naive_distance_to_default",
]

_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
_SOLVE_RTOL = 1e-8


@dataclass(frozen=True, slots=True)
class MertonSolution:
    """Solution of the Merton two-equation system.

    Attributes:
        asset_value: Asset value ``V`` that reproduces the equity value.
        asset_vol: Asset volatility ``sigma`` that reproduces the equity volatility.
        debt_value: Market value of the debt, ``V - E``.
        distance_to_default: Risk-neutral distance to default (``d2``).
        default_probability: Risk-neutral default probability ``N(-d2)``.
        credit_spread: Continuously compounded debt yield minus the risk-free rate.
    """

    asset_value: float
    asset_vol: float
    debt_value: float
    distance_to_default: float
    default_probability: float
    credit_spread: float


@dataclass(frozen=True, slots=True)
class KMVResult:
    """Result of the iterative asset-volatility estimate.

    Attributes:
        asset_values: Implied asset value for every equity observation.
        asset_vol: Annualised volatility of the implied asset log returns.
        asset_drift: GBM drift ``mu``: annualised mean asset log return plus
            ``asset_vol**2 / 2``.
        distance_to_default: Physical distance to default at the last observation.
        default_probability: ``N(-distance_to_default)``.
        iterations: Number of passes over the series until the volatility settled.
    """

    asset_values: tuple[float, ...]
    asset_vol: float
    asset_drift: float
    distance_to_default: float
    default_probability: float
    iterations: int


@dataclass(frozen=True, slots=True)
class NaiveDD:
    """Bharath-Shumway naive distance to default.

    Attributes:
        asset_vol: Naive asset volatility (value-weighted equity and debt volatility).
        debt_vol: Naive debt volatility ``0.05 + 0.25 * equity_vol``.
        distance_to_default: Naive distance to default.
        default_probability: ``N(-distance_to_default)``.
    """

    asset_vol: float
    debt_vol: float
    distance_to_default: float
    default_probability: float


def _check_finite(**values: float) -> None:
    for name, value in values.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
        ):
            raise ValueError(f"{name} must be a finite number")


def _check_positive(**values: float) -> None:
    for name, value in values.items():
        if value <= 0.0:
            raise ValueError(f"{name} must be positive")


def _check_merton(
    asset_value: float, debt_face: float, maturity: float, rate: float, asset_vol: float
) -> None:
    _check_finite(
        asset_value=asset_value,
        debt_face=debt_face,
        maturity=maturity,
        rate=rate,
        asset_vol=asset_vol,
    )
    _check_positive(
        asset_value=asset_value, debt_face=debt_face, maturity=maturity, asset_vol=asset_vol
    )


def _log_normal_cdf(x: float) -> float:
    """``ln N(x)``, with the Mills-ratio expansion where ``N(x)`` underflows."""
    if x > -30.0:
        return math.log(normal_cdf(x))
    x2 = x * x
    tail = -1.0 / x2 + 3.0 / x2**2 - 15.0 / x2**3 + 105.0 / x2**4  # error below 945 / x^10
    return -0.5 * x2 - math.log(-x) - _LOG_SQRT_2PI + math.log1p(tail)


def _d1_d2(
    asset_value: float, debt_face: float, maturity: float, rate: float, asset_vol: float
) -> tuple[float, float]:
    total = asset_vol * math.sqrt(maturity)
    d1 = (
        math.log(asset_value / debt_face) + (rate + 0.5 * asset_vol * asset_vol) * maturity
    ) / total
    return d1, d1 - total


def merton_equity(
    asset_value: float, debt_face: float, maturity: float, rate: float, asset_vol: float
) -> float:
    """Equity value ``V N(d1) - F exp(-r T) N(d2)``: a call on the assets struck at the debt."""
    _check_merton(asset_value, debt_face, maturity, rate, asset_vol)
    return bs_price(asset_value, debt_face, maturity, rate, asset_vol)


def merton_debt(
    asset_value: float, debt_face: float, maturity: float, rate: float, asset_vol: float
) -> float:
    """Debt value ``D = V N(-d1) + F exp(-r T) N(d2)``, equal to ``V - E``.

    The two positive terms are added directly, so there is no cancellation when the equity is
    worth almost all of the assets (very large ``asset_vol * sqrt(maturity)``).  A value
    below the smallest positive double (about 5e-324) is returned as 0.0;
    :func:`merton_credit_spread` stays finite there because it works in logarithms.
    """
    _check_merton(asset_value, debt_face, maturity, rate, asset_vol)
    d1, d2 = _d1_d2(asset_value, debt_face, maturity, rate, asset_vol)
    return asset_value * normal_cdf(-d1) + debt_face * math.exp(-rate * maturity) * normal_cdf(d2)


def merton_credit_spread(
    asset_value: float, debt_face: float, maturity: float, rate: float, asset_vol: float
) -> float:
    """Credit spread ``-ln(D / F) / T - r`` of the zero-coupon debt (continuous compounding).

    Evaluated as ``-ln(1 - put / (F exp(-r T))) / T`` while the put is worth less than half of
    the risk-free debt value (this keeps tiny spreads accurate), and otherwise from
    ``ln D = ln(V N(-d1) + F exp(-r T) N(d2))`` computed in logarithms, which does not
    underflow however large ``asset_vol * sqrt(maturity)`` is.
    """
    _check_merton(asset_value, debt_face, maturity, rate, asset_vol)
    put = bs_price(asset_value, debt_face, maturity, rate, asset_vol, kind="put")
    riskless = debt_face * math.exp(-rate * maturity)
    if put < 0.5 * riskless:
        # D / (F e^{-rT}) = 1 - put / (F e^{-rT})
        return -math.log1p(-put / riskless) / maturity
    d1, d2 = _d1_d2(asset_value, debt_face, maturity, rate, asset_vol)
    log_assets = math.log(asset_value) + _log_normal_cdf(-d1)
    log_face = math.log(debt_face) - rate * maturity + _log_normal_cdf(d2)
    hi, lo = max(log_assets, log_face), min(log_assets, log_face)
    log_debt = hi + math.log1p(math.exp(lo - hi))
    return -(log_debt - math.log(debt_face)) / maturity - rate


def distance_to_default(
    asset_value: float, debt_face: float, maturity: float, drift: float, asset_vol: float
) -> float:
    """Distance to default ``(ln(V / F) + (drift - sigma^2 / 2) T) / (sigma sqrt(T))``.

    The number of standard deviations by which the expected log asset value at ``maturity``
    exceeds the log debt.  ``drift = rate`` gives the Black-Scholes ``d2``.
    """
    _check_finite(
        asset_value=asset_value,
        debt_face=debt_face,
        maturity=maturity,
        drift=drift,
        asset_vol=asset_vol,
    )
    _check_positive(
        asset_value=asset_value, debt_face=debt_face, maturity=maturity, asset_vol=asset_vol
    )
    total = asset_vol * math.sqrt(maturity)
    return (
        math.log(asset_value / debt_face) + (drift - 0.5 * asset_vol * asset_vol) * maturity
    ) / total


def merton_default_probability(
    asset_value: float, debt_face: float, maturity: float, drift: float, asset_vol: float
) -> float:
    """Probability that ``V_T < F``: ``N(-DD)``.

    ``drift`` is the asset drift under the measure wanted: the risk-free rate gives the
    risk-neutral probability, the expected asset return gives the physical probability.
    """
    return normal_cdf(-distance_to_default(asset_value, debt_face, maturity, drift, asset_vol))


def _asset_from_equity(
    equity_value: float, debt_face: float, maturity: float, rate: float, asset_vol: float
) -> float:
    """Asset value whose Merton equity equals ``equity_value`` (unique: equity rises with V)."""
    lo = equity_value  # a call is worth less than its underlying
    hi = equity_value + debt_face * math.exp(-rate * maturity)  # and at least the forward value

    def gap(v: float) -> float:
        return bs_price(v, debt_face, maturity, rate, asset_vol) - equity_value

    if gap(hi) <= 0.0:  # asset_vol so small that the call has no time value
        return hi
    return brentq(gap, lo, hi, xtol=1e-14 * hi)


def merton_solve(
    equity_value: float, equity_vol: float, debt_face: float, maturity: float, rate: float
) -> MertonSolution:
    """Asset value and asset volatility from observed equity value and equity volatility.

    Solves ``E = V N(d1) - F exp(-r T) N(d2)`` and ``sigma_E E = N(d1) sigma V``.  The asset
    value is eliminated first (for each ``sigma`` the first equation has one root in
    ``(E, E + F exp(-r T)]``), which leaves one equation in ``sigma``.  Because the equity
    elasticity ``N(d1) V / E`` lies between 1 and ``(E + F exp(-r T)) / E``, the root is
    bracketed by ``sigma_E E / (E + F exp(-r T))`` and ``sigma_E`` and is found by Brent's
    method.

    Raises:
        ValueError: if an input is out of range, or if no pair is found that reproduces both
            inputs to a relative 1e-8.  A root always exists in exact arithmetic, so this
            happens only when floating point cannot resolve it, for example an equity value
            more than about 1e15 times smaller than the debt.
    """
    _check_finite(
        equity_value=equity_value,
        equity_vol=equity_vol,
        debt_face=debt_face,
        maturity=maturity,
        rate=rate,
    )
    _check_positive(
        equity_value=equity_value, equity_vol=equity_vol, debt_face=debt_face, maturity=maturity
    )
    root_t = math.sqrt(maturity)
    debt_pv = debt_face * math.exp(-rate * maturity)

    def implied_equity_vol(sigma: float) -> tuple[float, float]:
        v = _asset_from_equity(equity_value, debt_face, maturity, rate, sigma)
        d1 = (math.log(v / debt_face) + (rate + 0.5 * sigma * sigma) * maturity) / (sigma * root_t)
        return normal_cdf(d1) * sigma * v / equity_value, v

    def gap(sigma: float) -> float:
        return implied_equity_vol(sigma)[0] - equity_vol

    lo = equity_vol * equity_value / (equity_value + debt_pv)
    hi = equity_vol
    message = (
        "no asset value and asset volatility reproduce equity_value and equity_vol "
        f"for debt_face={debt_face!r}, maturity={maturity!r}, rate={rate!r}"
    )
    try:
        if gap(lo) >= 0.0:
            sigma = lo
        elif gap(hi) <= 0.0:
            sigma = hi
        else:
            sigma = brentq(gap, lo, hi, xtol=1e-15)
        fitted_vol, asset_value = implied_equity_vol(sigma)
        fitted_equity = bs_price(asset_value, debt_face, maturity, rate, sigma)
    except (RootError, OverflowError, ZeroDivisionError) as exc:
        raise ValueError(f"{message}: {exc}") from exc
    # the bracket always contains a root in exact arithmetic; reject a result that floating
    # point could not resolve (equity negligible next to the debt, or a vanishing time value)
    if (
        abs(fitted_equity - equity_value) > _SOLVE_RTOL * equity_value
        or abs(fitted_vol - equity_vol) > _SOLVE_RTOL * equity_vol
    ):
        raise ValueError(f"{message}: the equations cannot be resolved in floating point")
    dd = distance_to_default(asset_value, debt_face, maturity, rate, sigma)
    return MertonSolution(
        asset_value=asset_value,
        asset_vol=sigma,
        debt_value=merton_debt(asset_value, debt_face, maturity, rate, sigma),
        distance_to_default=dd,
        default_probability=normal_cdf(-dd),
        credit_spread=merton_credit_spread(asset_value, debt_face, maturity, rate, sigma),
    )


def _annualised_log_moments(values: Sequence[float], periods_per_year: int) -> tuple[float, float]:
    """Annualised mean and sample standard deviation (``n - 1``) of the log returns."""
    rets = [math.log(b / a) for a, b in zip(values[:-1], values[1:], strict=True)]
    n = len(rets)
    mean = math.fsum(rets) / n
    var = math.fsum((x - mean) ** 2 for x in rets) / (n - 1)
    return mean * periods_per_year, math.sqrt(var * periods_per_year)


def kmv_asset_volatility(
    equity_values: Sequence[float],
    debt_face: float,
    maturity: float,
    rate: float,
    *,
    periods_per_year: int = 252,
    tol: float = 1e-8,
    max_iter: int = 200,
) -> KMVResult:
    """Iterative asset volatility and drift from an equity value series.

    The procedure of Vassalou and Xing (2004) and Bharath and Shumway (2008):

    1. start from the annualised volatility of the equity log returns;
    2. with the current ``sigma``, invert the Merton equity formula at every observation to
       get an asset value series (the same ``debt_face``, ``maturity`` and ``rate`` each day);
    3. set ``sigma`` to the annualised sample standard deviation of the asset log returns;
    4. repeat 2-3 until ``sigma`` moves by less than ``tol``.

    The drift is ``mu = m + sigma^2 / 2`` with ``m`` the annualised mean asset log return, so
    that ``mu - sigma^2 / 2`` in :func:`distance_to_default` equals ``m``.

    Args:
        equity_values: Market value of equity, oldest first, at least 3 positive numbers.
        debt_face: Face value of debt (a common choice is short-term debt plus half of
            long-term debt; that is a convention, not something this function checks).
        maturity: Horizon in years (commonly 1).
        rate: Continuously compounded risk-free rate.
        periods_per_year: Observations per year, used to annualise.
        tol: Convergence threshold on ``sigma``.
        max_iter: Maximum number of passes.

    Raises:
        ValueError: on invalid input, a constant equity series, or no convergence within
            ``max_iter`` passes.
    """
    equity = finite_series(equity_values, "equity_values", minimum=3)
    _check_finite(debt_face=debt_face, maturity=maturity, rate=rate, tol=tol)
    if min(equity) <= 0.0:
        raise ValueError("equity_values must be positive")
    _check_positive(debt_face=debt_face, maturity=maturity, tol=tol)
    int_at_least(periods_per_year, "periods_per_year")
    int_at_least(max_iter, "max_iter")
    sigma = _annualised_log_moments(equity, periods_per_year)[1]
    if sigma <= 0.0:
        raise ValueError("equity_values must not be constant")
    for iteration in range(1, max_iter + 1):
        assets = [_asset_from_equity(e, debt_face, maturity, rate, sigma) for e in equity]
        mean, new_sigma = _annualised_log_moments(assets, periods_per_year)
        if new_sigma <= 0.0:
            raise ValueError("equity_values imply a constant asset value series")
        if abs(new_sigma - sigma) < tol:
            drift = mean + 0.5 * new_sigma * new_sigma
            dd = distance_to_default(assets[-1], debt_face, maturity, drift, new_sigma)
            return KMVResult(
                asset_values=tuple(assets),
                asset_vol=new_sigma,
                asset_drift=drift,
                distance_to_default=dd,
                default_probability=normal_cdf(-dd),
                iterations=iteration,
            )
        sigma = new_sigma
    raise ValueError(f"asset volatility did not converge within max_iter={max_iter} passes")


def naive_distance_to_default(
    equity_value: float,
    equity_vol: float,
    debt_face: float,
    expected_return: float,
    *,
    maturity: float = 1.0,
) -> NaiveDD:
    """Naive distance to default in the style of Bharath and Shumway (2008).

        naive debt vol   = 0.05 + 0.25 sigma_E
        naive asset vol  = E / (E + F) sigma_E + F / (E + F) (naive debt vol)
        naive DD         = (ln((E + F) / F) + (expected_return - naive asset vol^2 / 2) T)
                           / (naive asset vol sqrt(T))

    The asset value is approximated by ``E + F``.  A common choice for ``expected_return`` is
    the firm's stock return over the previous year.  The constants 0.05 and 0.25 are the
    ones usually attributed to the paper; the paper itself was not opened to check them, so
    the tests rely on a hand calculation of the formula above.
    """
    _check_finite(
        equity_value=equity_value,
        equity_vol=equity_vol,
        debt_face=debt_face,
        expected_return=expected_return,
        maturity=maturity,
    )
    _check_positive(
        equity_value=equity_value, equity_vol=equity_vol, debt_face=debt_face, maturity=maturity
    )
    total = equity_value + debt_face
    debt_vol = 0.05 + 0.25 * equity_vol
    asset_vol = equity_value / total * equity_vol + debt_face / total * debt_vol
    dd = distance_to_default(total, debt_face, maturity, expected_return, asset_vol)
    return NaiveDD(
        asset_vol=asset_vol,
        debt_vol=debt_vol,
        distance_to_default=dd,
        default_probability=normal_cdf(-dd),
    )


def black_cox_default_probability(
    asset_value: float,
    barrier: float,
    maturity: float,
    drift: float,
    asset_vol: float,
    *,
    debt_face: float | None = None,
) -> float:
    """First-passage default probability with a flat barrier.

    Default happens the first time ``V_t <= barrier`` for ``0 <= t <= T`` (continuous
    monitoring).  With ``b = ln(barrier / V)``, ``m = drift - sigma^2 / 2`` and
    ``s = sigma sqrt(T)``:

        PD = N((b - m T) / s) + exp(2 m b / sigma^2) N((b + m T) / s).

    When ``debt_face`` is given (it must be at least ``barrier``), the firm also defaults at
    ``T`` if ``V_T < debt_face``.  With ``k = ln(debt_face / V)``:

        PD = 1 - N((m T - k) / s) + exp(2 m b / sigma^2) N((2 b - k + m T) / s).

    Returns 1.0 when ``asset_value <= barrier`` (the firm is already in default).  As
    ``barrier -> 0`` with ``debt_face`` set, the result tends to
    :func:`merton_default_probability`.
    """
    _check_finite(
        asset_value=asset_value,
        barrier=barrier,
        maturity=maturity,
        drift=drift,
        asset_vol=asset_vol,
    )
    _check_positive(
        asset_value=asset_value, barrier=barrier, maturity=maturity, asset_vol=asset_vol
    )
    if debt_face is not None:
        _check_finite(debt_face=debt_face)
        if debt_face < barrier:
            raise ValueError("debt_face must be at least barrier")
    if asset_value <= barrier:
        return 1.0
    b = math.log(barrier / asset_value)
    m = drift - 0.5 * asset_vol * asset_vol
    s = asset_vol * math.sqrt(maturity)
    k = b if debt_face is None else math.log(debt_face / asset_value)
    # exp(2mb/sigma^2) N(x) evaluated in logs: the product is bounded although the exponential
    # alone can overflow for strongly negative drift
    reflected = math.exp(
        2.0 * m * b / (asset_vol * asset_vol) + _log_normal_cdf((2.0 * b - k + m * maturity) / s)
    )
    return min(1.0, max(0.0, normal_cdf((k - m * maturity) / s) + reflected))
