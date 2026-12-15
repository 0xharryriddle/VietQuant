"""Backtests of value-at-risk and expected-shortfall forecasts (standard library only).

Sign convention, used by every function of :mod:`vietquant.risk`: ``returns`` are
profit-and-loss numbers or returns, with losses negative.  ``var`` and ``es`` are forecasts of
positive loss numbers at coverage level ``level`` (0.99 means a loss beyond ``var`` is expected
on 1% of the periods), in the units of ``returns``.  A violation (also called exception, hit) is
``-return > var``.  ``var[t]`` must be the forecast made *before* period ``t`` for ``returns[t]``;
:func:`vietquant.fund.risk.var_series` puts the forecast made with data through ``t`` at index
``t``, so it must be shifted by one period before it is scored: :func:`align_forecasts` does it
(``var_series(...)[:-1]`` with ``returns[1:]``), and ``violation_series``,
``count_violations`` and ``backtest_report`` take ``forecasts_through_t=True`` to do it
themselves.  Scoring ``var_series(...)`` against ``returns`` directly lets the forecast see the
return it is judging, which flatters every test below.  ``None`` entries of ``var`` (the
warm-up convention of ``var_series``), of ``es`` or of ``returns`` are skipped and the remaining
periods are treated as consecutive.  With ``p = 1 - level``, ``x`` violations in ``n`` scored
periods and ``0 log 0 = 0`` throughout:

* Kupiec proportion of failures: ``LR_pof = -2 ln[(1-p)^(n-x) p^x / ((1-x/n)^(n-x) (x/n)^x)]``,
  chi-square(1).  Time until first failure at period ``v``:
  ``LR_tuff = -2 ln[p (1-p)^(v-1) / ((1/v) (1-1/v)^(v-1))]``, chi-square(1).
* Christoffersen: with ``n_ij`` the number of transitions from state ``i`` to state ``j``
  (1 = violation), ``pi01 = n01/(n00+n01)``, ``pi11 = n11/(n10+n11)``,
  ``pi = (n01+n11)/(n-1)``:
  ``LR_ind = -2 ln[(1-pi)^(n00+n10) pi^(n01+n11) / ((1-pi01)^n00 pi01^n01 (1-pi11)^n10 pi11^n11)]``,
  chi-square(1), and ``LR_cc = -2 ln[(1-p)^(n00+n10) p^(n01+n11) / (same denominator)]``,
  chi-square(2).  ``LR_cc = LR_uc + LR_ind`` holds exactly when ``LR_uc`` is the Kupiec statistic
  of the ``n - 1`` transitions (the likelihood conditional on the first observation); this is
  ``pof="transitions"``.  ``pof="full"`` defines ``LR_cc`` as the full-sample ``LR_pof`` plus
  ``LR_ind`` (the convention of R ``rugarch::VaRTest``), which is not an exact likelihood ratio.
* Christoffersen-Pelletier: durations ``D`` between violations follow a Weibull law with
  survival ``exp(-(a D)^b)``; the first and last spells are censored when the sample does not
  start or end with a violation.  ``LR = 2 (logL(a_hat, b_hat) - logL(a_hat_1, 1))``,
  chi-square(1); ``b < 1`` means clustered violations.
* Engle-Manganelli dynamic quantile: regress ``Hit_t = 1{violation} - p`` on a constant,
  ``Hit_(t-1..t-k)``, ``var_t`` and any extra regressors;
  ``DQ = Hit'X (X'X)^-1 X'Hit / (p (1-p))``, chi-square(number of columns of ``X``).
* Basel traffic light: with ``F`` the binomial(n, p) distribution function, green if
  ``F(x) < 0.95``, yellow if ``0.95 <= F(x) < 0.9999``, red otherwise.
* Acerbi-Szekely: ``Z1 = mean over violations of (X_t / ES_t) + 1`` and
  ``Z2 = sum over violations of X_t / (n p ES_t) + 1``.  Both have mean 0 under a correct model
  and are negative when ES is understated.  P-values are lower-tail Monte Carlo p-values
  ``(1 + #{Z_sim <= Z}) / (M + 1)`` under the stated model.
* McNeil-Frey: residuals ``r_t = (-X_t - ES_t) / sigma_t`` on violation periods have mean 0
  under a correct model.  One-sided bootstrap-t test of ``mean = 0`` against ``mean > 0``.

Public functions:

* :func:`align_forecasts` -- pair forecasts made through ``t`` with the return of ``t + 1``.
* :func:`violation_series` -- the 0/1 hit series of the scored periods.
* :func:`count_violations` -- counts, rate and expected count.
* :func:`kupiec_pof` -- proportion-of-failures test (wraps
  :func:`vietquant.stats.conformal.kupiec_test`).
* :func:`kupiec_tuff` -- time-until-first-failure test.
* :func:`transition_counts` -- ``(n00, n01, n10, n11)`` of a hit series.
* :func:`christoffersen_independence` -- first-order Markov independence test.
* :func:`christoffersen_conditional_coverage` -- joint coverage and independence test.
* :func:`christoffersen_pelletier_duration` -- Weibull duration independence test.
* :func:`dynamic_quantile_test` -- Engle-Manganelli DQ test.
* :func:`basel_traffic_light` and :func:`basel_traffic_light_table` -- the three-zone approach.
* :func:`acerbi_szekely_z1`, :func:`acerbi_szekely_z2` -- the ES statistics;
  :func:`acerbi_szekely_test` -- a statistic with its simulated p-value.
* :func:`mcneil_frey_test` -- bootstrap test of zero-mean exceedance residuals.
* :func:`backtest_report` -- runs the applicable tests and returns one frozen report.

References:
    Kupiec, P. (1995), "Techniques for verifying the accuracy of risk measurement models",
    Journal of Derivatives 3(2), 73-84, doi:10.3905/jod.1995.407942.
    Christoffersen, P. (1998), "Evaluating interval forecasts", International Economic Review
    39(4), 841, doi:10.2307/2527341.
    Christoffersen, P. and Pelletier, D. (2004), "Backtesting value-at-risk: a duration-based
    approach", Journal of Financial Econometrics 2(1), 84-108, doi:10.1093/jjfinec/nbh004.
    Engle, R. and Manganelli, S. (2004), "CAViaR: conditional autoregressive value at risk by
    regression quantiles", Journal of Business and Economic Statistics 22(4), 367-381,
    doi:10.1198/073500104000000370.
    Basle Committee on Banking Supervision (1996), "Supervisory framework for the use of
    'backtesting' in conjunction with the internal models approach to market risk capital
    requirements", January 1996, Tables 1 and 2 and the notes to Table 2.  Read from
    https://www.bis.org/publications/199601-standards-supervisory-framework-use-backtesting-conjunction-internal-models-approach-market-risk-capital.pdf
    Acerbi, C. and Szekely, B. (2014), "Backtesting expected shortfall", MSCI research paper,
    December 2014 (tests 1 and 2, Table 4).  Read from
    https://www.msci.com/documents/10199/22aa9922-f874-4060-b77a-0f0e267a489b
    McNeil, A. and Frey, R. (2000), "Estimation of tail-related risk measures for
    heteroscedastic financial time series: an extreme value approach", Journal of Empirical
    Finance 7(3-4), 271-300, doi:10.1016/S0927-5398(00)00012-8.
    Efron, B. and Tibshirani, R. (1993), An Introduction to the Bootstrap, Chapman and Hall
    (the bootstrap-t test of a mean).

What this module does not do: it does not compute VaR or ES (see
:mod:`vietquant.portfolio.risk`, :mod:`vietquant.portfolio.riskmeasures`,
:mod:`vietquant.fund.risk`, :mod:`vietquant.stats.evt`), it has no multivariate or multi-level
backtests, no model-confidence set, and no FRTB capital aggregation.  All tests assume one
forecast per period with no overlap between periods.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

from vietquant.numerics import brentq, lstsq
from vietquant.numerics.linalg import LinAlgError
from vietquant.stats._validate import int_at_least, same_length
from vietquant.stats.conformal import kupiec_test
from vietquant.stats.distributions import chi2_sf

__all__ = [
    "BASEL_PLUS_FACTORS",
    "BacktestReport",
    "ConditionalCoverageTest",
    "CoverageTest",
    "DurationTest",
    "ESBacktest",
    "IndependenceTest",
    "McNeilFreyTest",
    "TrafficLight",
    "TrafficLightRow",
    "ViolationCount",
    "acerbi_szekely_test",
    "acerbi_szekely_z1",
    "acerbi_szekely_z2",
    "align_forecasts",
    "backtest_report",
    "basel_traffic_light",
    "basel_traffic_light_table",
    "christoffersen_conditional_coverage",
    "christoffersen_independence",
    "christoffersen_pelletier_duration",
    "count_violations",
    "dynamic_quantile_test",
    "kupiec_pof",
    "kupiec_tuff",
    "mcneil_frey_test",
    "transition_counts",
    "violation_series",
]

#: Increase of the multiplication factor in the yellow zone for 250 observations at 99%
#: (BCBS 1996, Table 2), keyed by the number of exceptions.  Green is 0.00 and red is 1.00.
BASEL_PLUS_FACTORS: dict[int, float] = {5: 0.40, 6: 0.50, 7: 0.65, 8: 0.75, 9: 0.85}

_YELLOW_START = 0.95
_RED_START = 0.9999
_ZONE_TOL = 1e-9
_WEIBULL_B_RANGE = (0.001, 10.0)

Sampler = Callable[[random.Random], Sequence[float]]


# --------------------------------------------------------------------------------------
# Validation and alignment
# --------------------------------------------------------------------------------------
def _check_level(level: float) -> float:
    if isinstance(level, bool) or not isinstance(level, int | float) or not math.isfinite(level):
        raise ValueError(f"level must be a finite number, got {level!r}")
    if not 0.5 < level < 1.0:
        raise ValueError(f"level must be strictly between 0.5 and 1, got {level!r}")
    return float(level)


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{name} must contain only finite numbers or None")
    return float(value)


def _aligned(
    returns: Sequence[float | None],
    minimum: int = 1,
    **forecasts: Sequence[float | None] | None,
) -> tuple[list[float], dict[str, list[float]]]:
    """Scored periods: rows where the return and every given forecast series are not ``None``.

    Forecast series must be positive (losses are positive numbers).  Series passed as ``None``
    are left out.
    """
    given = {k: v for k, v in forecasts.items() if v is not None}
    same_length(returns=returns, **given)
    keep = [
        i
        for i, r in enumerate(returns)
        if r is not None and all(series[i] is not None for series in given.values())
    ]
    rets = [_finite(returns[i], "returns") for i in keep]
    out: dict[str, list[float]] = {}
    for name, series in given.items():
        values = [_finite(series[i], name) for i in keep]
        if any(v <= 0.0 for v in values):
            raise ValueError(f"{name} must be positive (a loss forecast is a positive number)")
        out[name] = values
    if len(rets) < minimum:
        raise ValueError(f"returns needs at least {minimum} scored periods, got {len(rets)}")
    return rets, out


def _check_hits(hits: Sequence[int], minimum: int = 1) -> list[int]:
    out: list[int] = []
    for h in hits:
        if h not in (0, 1):
            raise ValueError("hits must contain only 0 and 1")
        out.append(int(h))
    if len(out) < minimum:
        raise ValueError(f"hits needs at least {minimum} observations, got {len(out)}")
    return out


def _xlogy(x: float, y: float) -> float:
    return x * math.log(y) if x else 0.0


# --------------------------------------------------------------------------------------
# Violations
# --------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ViolationCount:
    """Violation counts of a backtest.

    ``n`` scored periods, ``violations`` of them with ``-return > var``, ``rate = violations / n``,
    ``expected_rate = 1 - level`` and ``expected = n (1 - level)``.
    """

    n: int
    violations: int
    rate: float
    expected_rate: float
    expected: float


def align_forecasts(
    returns: Sequence[float | None], forecasts: Sequence[float | None]
) -> tuple[list[float | None], list[float | None]]:
    """``(returns[1:], forecasts[:-1])``: forecast ``t`` is paired with the return of ``t + 1``.

    Use it for forecasts stamped with the last data they used, such as
    :func:`vietquant.fund.risk.var_series`, whose element ``t`` is made with data through period
    ``t``.  Call it once per forecast series (``var``, ``es``, ``sigma``); the returns half is
    the same each time.  The inputs must have equal length and at least two periods.
    """
    same_length(returns=returns, forecasts=forecasts)
    if len(returns) < 2:
        raise ValueError("need at least two periods to pair a forecast with the next return")
    return list(returns[1:]), list(forecasts[:-1])


def violation_series(
    returns: Sequence[float | None],
    var: Sequence[float | None],
    *,
    forecasts_through_t: bool = False,
) -> list[int]:
    """Hit series of the scored periods: 1 where ``-return > var``, else 0.

    Periods where ``var`` or the return is ``None`` are skipped, so the result can be shorter
    than the inputs.  A loss exactly equal to ``var`` is not a violation.  With
    ``forecasts_through_t=True`` element ``t`` of ``var`` is a forecast made with data through
    period ``t`` and is scored against ``returns[t + 1]`` (see :func:`align_forecasts`).
    """
    if forecasts_through_t:
        returns, var = align_forecasts(returns, var)
    rets, f = _aligned(returns, var=var)
    return [1 if -r > v else 0 for r, v in zip(rets, f["var"], strict=True)]


def count_violations(
    returns: Sequence[float | None],
    var: Sequence[float | None],
    level: float,
    *,
    forecasts_through_t: bool = False,
) -> ViolationCount:
    """Number of scored periods and violations, with the rate expected at ``level``.

    ``forecasts_through_t`` is as in :func:`violation_series`.
    """
    p = 1.0 - _check_level(level)
    hits = violation_series(returns, var, forecasts_through_t=forecasts_through_t)
    n, x = len(hits), sum(hits)
    return ViolationCount(n, x, x / n, p, n * p)


# --------------------------------------------------------------------------------------
# Kupiec
# --------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class CoverageTest:
    """A chi-square test: ``statistic``, ``pvalue`` from chi-square with ``df`` degrees."""

    name: str
    statistic: float
    pvalue: float
    df: int


def kupiec_pof(violations: int, n: int, level: float) -> CoverageTest:
    """Kupiec (1995) proportion-of-failures test of ``violations / n == 1 - level``.

    The numbers are those of :func:`vietquant.stats.conformal.kupiec_test` with
    ``expected = 1 - level``.  With no violations the statistic is ``-2 n ln(level)``.
    """
    p = 1.0 - _check_level(level)
    lr, pvalue = kupiec_test(violations, n, p)
    return CoverageTest("kupiec_pof", lr, pvalue, 1)


def kupiec_tuff(first_violation: int, level: float) -> CoverageTest:
    """Kupiec (1995) time-until-first-failure test.

    ``first_violation`` is the 1-based index of the period of the first violation.  The test
    uses that single number, so its power is low; it is undefined when no violation occurred.
    """
    p = 1.0 - _check_level(level)
    v = int_at_least(first_violation, "first_violation", 1)
    loglik_null = math.log(p) + (v - 1) * math.log1p(-p)
    loglik_alt = -math.log(v) + _xlogy(v - 1, 1.0 - 1.0 / v) if v > 1 else 0.0
    lr = max(0.0, -2.0 * (loglik_null - loglik_alt))
    return CoverageTest("kupiec_tuff", lr, chi2_sf(lr, 1), 1)


# --------------------------------------------------------------------------------------
# Christoffersen
# --------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class IndependenceTest:
    """Christoffersen (1998) independence test.

    ``n00, n01, n10, n11`` are the transition counts (``n01`` = no violation followed by a
    violation).  ``pi01`` and ``pi11`` are the violation frequencies after a quiet period and
    after a violation; either is ``None`` when its conditioning state never occurred.  ``pi``
    is the pooled frequency over the transitions.  ``statistic`` is ``LR_ind``, chi-square(1).
    """

    n00: int
    n01: int
    n10: int
    n11: int
    pi01: float | None
    pi11: float | None
    pi: float
    statistic: float
    pvalue: float


@dataclass(frozen=True, slots=True)
class ConditionalCoverageTest:
    """Christoffersen (1998) conditional-coverage test.

    ``lr_uc`` (chi-square 1), ``lr_ind`` (chi-square 1) and ``lr_cc`` (chi-square 2) with their
    p-values.  ``pof`` says which unconditional statistic was used (see the module docstring);
    ``independence`` holds the transition counts.
    """

    lr_uc: float
    pvalue_uc: float
    lr_ind: float
    pvalue_ind: float
    lr_cc: float
    pvalue_cc: float
    pof: str
    independence: IndependenceTest


def transition_counts(hits: Sequence[int]) -> tuple[int, int, int, int]:
    """``(n00, n01, n10, n11)``: counts of consecutive pairs ``(hits[t-1], hits[t])``."""
    h = _check_hits(hits, 2)
    counts = [0, 0, 0, 0]
    for prev, cur in zip(h, h[1:], strict=False):
        counts[2 * prev + cur] += 1
    return counts[0], counts[1], counts[2], counts[3]


def _markov_loglik(n00: int, n01: int, n10: int, n11: int) -> float:
    out = 0.0
    if n00 + n01:
        pi01 = n01 / (n00 + n01)
        out += _xlogy(n00, 1.0 - pi01) + _xlogy(n01, pi01)
    if n10 + n11:
        pi11 = n11 / (n10 + n11)
        out += _xlogy(n10, 1.0 - pi11) + _xlogy(n11, pi11)
    return out


def christoffersen_independence(hits: Sequence[int]) -> IndependenceTest:
    """Christoffersen (1998) test that violations do not depend on the previous period.

    Degenerate cases, with ``0 log 0 = 0``: with no violation, or a violation in every period,
    both likelihoods are equal, so ``LR_ind = 0`` and the p-value is 1 (the test has no power).
    With violations but no consecutive pair (``n11 = 0``), ``pi11 = 0`` and the statistic is
    finite and small.  The test only sees dependence at lag 1.
    """
    n00, n01, n10, n11 = transition_counts(hits)
    total = n00 + n01 + n10 + n11
    pi = (n01 + n11) / total
    pooled = _xlogy(n00 + n10, 1.0 - pi) + _xlogy(n01 + n11, pi)
    lr = max(0.0, 2.0 * (_markov_loglik(n00, n01, n10, n11) - pooled))
    pi01 = n01 / (n00 + n01) if n00 + n01 else None
    pi11 = n11 / (n10 + n11) if n10 + n11 else None
    return IndependenceTest(n00, n01, n10, n11, pi01, pi11, pi, lr, chi2_sf(lr, 1))


def christoffersen_conditional_coverage(
    hits: Sequence[int],
    level: float,
    *,
    pof: Literal["transitions", "full"] = "transitions",
) -> ConditionalCoverageTest:
    """Christoffersen (1998) joint test of correct coverage and independence.

    ``pof="transitions"`` (default): ``lr_uc`` is the Kupiec statistic of the ``n - 1``
    transitions and ``lr_cc`` is the exact likelihood ratio of an iid Bernoulli(``1 - level``)
    series against a first-order Markov chain, conditional on the first observation; then
    ``lr_cc == lr_uc + lr_ind``.  ``pof="full"``: ``lr_uc`` is the Kupiec statistic of all ``n``
    observations and ``lr_cc`` is defined as ``lr_uc + lr_ind``.  The two differ by the
    contribution of the first observation.
    """
    p = 1.0 - _check_level(level)
    if pof not in ("transitions", "full"):
        raise ValueError("pof must be 'transitions' or 'full'")
    h = _check_hits(hits, 2)
    ind = christoffersen_independence(h)
    quiet, viol = ind.n00 + ind.n10, ind.n01 + ind.n11
    if pof == "transitions":
        lr_uc, p_uc = kupiec_test(viol, quiet + viol, p)
        null = _xlogy(quiet, 1.0 - p) + _xlogy(viol, p)
        lr_cc = max(0.0, 2.0 * (_markov_loglik(ind.n00, ind.n01, ind.n10, ind.n11) - null))
    else:
        lr_uc, p_uc = kupiec_test(sum(h), len(h), p)
        lr_cc = lr_uc + ind.statistic
    return ConditionalCoverageTest(
        lr_uc, p_uc, ind.statistic, ind.pvalue, lr_cc, chi2_sf(lr_cc, 2), pof, ind
    )


# --------------------------------------------------------------------------------------
# Christoffersen-Pelletier duration test
# --------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class DurationTest:
    """Christoffersen-Pelletier (2004) Weibull duration test.

    ``b`` is the fitted Weibull shape (1 = no memory, below 1 = clustered violations), ``a`` the
    fitted rate, ``statistic`` the likelihood ratio against ``b = 1`` (chi-square 1),
    ``durations`` the number of spells and ``uncensored`` how many of them are complete.
    """

    b: float
    a: float
    statistic: float
    pvalue: float
    durations: int
    uncensored: int


def _durations(h: list[int]) -> tuple[list[int], list[bool]]:
    idx = [i + 1 for i, v in enumerate(h) if v]
    d = [b - a for a, b in zip(idx, idx[1:], strict=False)]
    c = [False] * len(d)
    if h[0] == 0:
        d.insert(0, idx[0])
        c.insert(0, True)
    if h[-1] == 0:
        d.append(len(h) - idx[-1])
        c.append(True)
    return d, c


def christoffersen_pelletier_duration(hits: Sequence[int]) -> DurationTest:
    """Weibull duration-based independence test of Christoffersen and Pelletier (2004).

    Durations are the numbers of periods between consecutive violations.  The spell before the
    first violation and the spell after the last one are censored unless the sample starts or
    ends with a violation.  The Weibull shape ``b`` is searched in ``[0.001, 10]`` (the range of
    R ``rugarch::VaRDurTest``) with the rate ``a`` profiled out in closed form.

    Raises ``ValueError`` when the test cannot be run.  It needs at least two complete
    (uncensored) durations, that is three violations, or two when the sample starts or ends
    with one: with a single complete duration the profile likelihood increases without bound
    in ``b`` and any statistic would come from the search range alone.  It also raises when
    the fitted shape lies on a bound of the search range (for example equally spaced
    violations), because the likelihood ratio is then not a chi-square statistic.  The
    chi-square law is asymptotic in the number of durations and is liberal for the handful of
    violations of a one-year sample at 99% (see the docs page for a measured rate).
    """
    h = _check_hits(hits, 2)
    if sum(h) < 2:
        raise ValueError("hits needs at least two violations for the duration test")
    d, c = _durations(h)
    nu = c.count(False)
    if nu < 2:
        raise ValueError(
            "hits needs at least two complete durations between violations for the duration test"
        )
    d_max = float(max(d))
    scaled = [v / d_max for v in d]
    logs = [math.log(v) for v in scaled]
    sum_log_unc = math.fsum(lg for lg, cens in zip(logs, c, strict=True) if not cens)

    def profile(b: float) -> float:
        # log-likelihood at the best rate for this shape: a^b = nu / sum(D^b)
        s = math.fsum(math.exp(b * lg) for lg in logs)
        return nu * (math.log(nu / s) + math.log(b) - 1.0) + (b - 1.0) * sum_log_unc

    def score(b: float) -> float:
        w = [math.exp(b * lg) for lg in logs]
        mean_log = math.fsum(wi * lg for wi, lg in zip(w, logs, strict=True)) / math.fsum(w)
        return nu / b + sum_log_unc - nu * mean_log

    lo, hi = _WEIBULL_B_RANGE
    # the score is strictly decreasing in b, so the profile likelihood has one maximum
    if score(hi) >= 0.0 or score(lo) <= 0.0:
        raise ValueError(
            "hits gives a Weibull shape on the bound of the search range [0.001, 10]; "
            "the duration test has no valid statistic for this sample"
        )
    b = brentq(score, lo, hi)
    lr = max(0.0, 2.0 * (profile(b) - profile(1.0)))
    s = math.fsum(math.exp(b * lg) for lg in logs)
    a = (nu / s) ** (1.0 / b) / d_max
    return DurationTest(b, a, lr, chi2_sf(lr, 1), len(d), nu)


# --------------------------------------------------------------------------------------
# Engle-Manganelli dynamic quantile test
# --------------------------------------------------------------------------------------
def dynamic_quantile_test(
    returns: Sequence[float | None],
    var: Sequence[float | None],
    level: float,
    *,
    lags: int = 4,
    include_var: bool = True,
    regressors: Sequence[Sequence[float]] | None = None,
) -> CoverageTest:
    """Engle-Manganelli (2004) dynamic-quantile test.

    Regresses ``Hit_t = 1{-return_t > var_t} - (1 - level)`` on a constant, ``lags`` lags of
    ``Hit``, the current forecast ``var_t`` (unless ``include_var=False``) and each series of
    ``regressors`` (aligned with ``returns``; lag them yourself so that they are known before
    period ``t``).  Returns ``DQ`` with ``df`` equal to the number of regression columns.

    The regression needs columns that are not collinear, otherwise ``ValueError`` is raised.
    That happens with a constant ``var`` series when ``include_var=True``, and with
    ``lags >= 1`` when the sample has no violation (every lag of ``Hit`` is then constant).
    With ``lags=0`` a sample without violations is not an error: ``Hit`` is the constant
    ``-(1 - level)`` and the statistic is ``n (1 - level) / level`` when the constant is the
    only regressor.  The chi-square law is asymptotic; with few expected violations the test
    over-rejects.
    """
    p = 1.0 - _check_level(level)
    k = int_at_least(lags, "lags", 0)
    extra = list(regressors) if regressors is not None else []
    same_length(returns=returns, var=var, **{f"regressors[{i}]": s for i, s in enumerate(extra)})
    keep = [
        i
        for i, (r, q) in enumerate(zip(returns, var, strict=True))
        if r is not None and q is not None
    ]
    rets, f = _aligned([returns[i] for i in keep], var=[var[i] for i in keep])
    v = f["var"]
    cols = [[_finite(series[i], "regressors") for i in keep] for series in extra]
    hit = [(1.0 if -r > q else 0.0) - p for r, q in zip(rets, v, strict=True)]
    n = len(hit)
    width = 1 + k + (1 if include_var else 0) + len(cols)
    if n - k <= width:
        raise ValueError(f"returns needs more than {k + width} scored periods for the DQ test")
    x = []
    for t in range(k, n):
        row = [1.0, *(hit[t - j] for j in range(1, k + 1))]
        if include_var:
            row.append(v[t])
        row.extend(col[t] for col in cols)
        x.append(row)
    y = hit[k:]
    try:
        beta = lstsq(x, y)
    except LinAlgError:
        raise ValueError(
            "the DQ regressors are collinear (constant var, no violations, or too few "
            "observations); change lags, include_var or regressors"
        ) from None
    fitted = [math.fsum(b * xi for b, xi in zip(beta, row, strict=True)) for row in x]
    dq = math.fsum(fv * yv for fv, yv in zip(fitted, y, strict=True)) / (p * (1.0 - p))
    dq = max(0.0, dq)
    return CoverageTest("dynamic_quantile", dq, chi2_sf(dq, width), width)


# --------------------------------------------------------------------------------------
# Basel traffic light
# --------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class TrafficLight:
    """Basel three-zone result.

    ``cumulative_probability`` is ``P(X <= violations)`` for ``X`` binomial(``n``,
    ``1 - level``).  ``zone`` is ``"green"``, ``"yellow"`` or ``"red"``; ``yellow_start`` and
    ``red_start`` are the smallest violation counts of those zones.  ``plus_factor`` is the
    increase of the multiplication factor: 0.0 in green, 1.0 in red, the BCBS (1996) Table 2
    value in yellow for 250 observations at 99%, and ``None`` in yellow for any other sample
    size or level (the Committee tabulated the yellow steps only for that case).
    """

    violations: int
    n: int
    level: float
    cumulative_probability: float
    zone: str
    plus_factor: float | None
    yellow_start: int
    red_start: int


@dataclass(frozen=True, slots=True)
class TrafficLightRow:
    """One row of the traffic-light table: ``probability`` is ``P(X = violations)``."""

    violations: int
    probability: float
    cumulative_probability: float
    zone: str
    plus_factor: float | None


def _binomial_pmf(n: int, p: float) -> list[float]:
    log_p, log_q = math.log(p), math.log1p(-p)
    lg_n = math.lgamma(n + 1)
    return [
        math.exp(lg_n - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * log_p + (n - k) * log_q)
        for k in range(n + 1)
    ]


def _zone(cumulative: float, violations: int) -> str:
    # the boundaries are "equals or exceeds"; the tolerance keeps a cumulative probability that
    # is exactly 95% or 99.99% in exact arithmetic on the right side of the comparison
    if violations == 0 or cumulative < _YELLOW_START - _ZONE_TOL:
        return "green"
    return "yellow" if cumulative < _RED_START - _ZONE_TOL else "red"


def _plus_factor(zone: str, violations: int, n: int, level: float) -> float | None:
    if zone == "green":
        return 0.0
    if zone == "red":
        return 1.0
    return BASEL_PLUS_FACTORS[violations] if n == 250 and level == 0.99 else None


def basel_traffic_light_table(n: int = 250, level: float = 0.99) -> list[TrafficLightRow]:
    """Rows for 0 violations up to the first red count (which stands for "that many or more").

    For ``n = 250`` and ``level = 0.99`` this is Table 2 of BCBS (1996): green 0-4, yellow 5-9,
    red from 10, with cumulative probabilities 8.11%, 28.58%, 54.32%, 75.81%, 89.22%, 95.88%,
    98.63%, 99.60%, 99.89%, 99.97% and 99.99%.
    """
    lv = _check_level(level)
    int_at_least(n, "n", 1)
    pmf = _binomial_pmf(n, 1.0 - lv)
    rows: list[TrafficLightRow] = []
    cumulative = 0.0
    for k, prob in enumerate(pmf):
        cumulative = min(1.0, cumulative + prob)
        zone = _zone(cumulative, k)
        rows.append(TrafficLightRow(k, prob, cumulative, zone, _plus_factor(zone, k, n, lv)))
        if zone == "red":
            break
    return rows


def basel_traffic_light(violations: int, n: int = 250, level: float = 0.99) -> TrafficLight:
    """Basel zone of ``violations`` exceptions in ``n`` observations at coverage ``level``.

    The yellow zone starts at the smallest count whose binomial cumulative probability is at
    least 95% and the red zone where it is at least 99.99% (BCBS 1996, notes to Table 2, which
    states this rule for sample sizes other than 250).  Zero violations are always green, which
    only matters for samples so short that ``level ** n >= 0.95``.  The Committee defined the
    framework for 99% one-day VaR; other levels apply the same rule and are not a regulatory
    statement.
    """
    lv = _check_level(level)
    int_at_least(n, "n", 1)
    if isinstance(violations, bool) or not isinstance(violations, int) or not 0 <= violations <= n:
        raise ValueError("violations must be an integer in [0, n]")
    pmf = _binomial_pmf(n, 1.0 - lv)
    cumulative = at = 0.0
    yellow = red = n
    for k, prob in enumerate(pmf):
        cumulative = min(1.0, cumulative + prob)
        if k == violations:
            at = cumulative
        if k and _zone(cumulative, k) != "green":
            yellow = min(yellow, k)
            if _zone(cumulative, k) == "red":
                red = k
                break
    if violations > red:
        at = min(1.0, math.fsum(pmf[: violations + 1]))
    zone = "red" if violations >= red else "yellow" if violations >= yellow else "green"
    return TrafficLight(
        violations, n, lv, at, zone, _plus_factor(zone, violations, n, lv), yellow, red
    )


# --------------------------------------------------------------------------------------
# Expected-shortfall backtests
# --------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ESBacktest:
    """Acerbi-Szekely statistic with its simulated p-value.

    ``statistic`` is ``"z1"`` or ``"z2"`` and ``value`` its realised value (0 expected, negative
    when losses beyond VaR are larger or more frequent than forecast).  ``pvalue`` is the
    lower-tail Monte Carlo p-value from ``n_sims`` usable simulated paths (paths without a
    violation are not usable for ``z1``).  ``n`` and ``violations`` describe the sample.
    """

    statistic: str
    value: float
    pvalue: float
    n: int
    violations: int
    n_sims: int


@dataclass(frozen=True, slots=True)
class McNeilFreyTest:
    """McNeil-Frey (2000) exceedance-residual test.

    ``mean_residual`` is the mean of ``(-return - es) / sigma`` over the violations (positive
    when ES is understated), ``statistic`` its t-ratio and ``pvalue`` the one-sided bootstrap
    p-value of mean 0 against a positive mean, from ``n_boot`` resamples of ``n_exceedances``
    residuals.
    """

    mean_residual: float
    statistic: float
    pvalue: float
    n_exceedances: int
    n_boot: int


def _z1(rets: Sequence[float], var: Sequence[float], es: Sequence[float]) -> float | None:
    terms = [r / e for r, v, e in zip(rets, var, es, strict=True) if -r > v]
    return math.fsum(terms) / len(terms) + 1.0 if terms else None


def _z2(rets: Sequence[float], var: Sequence[float], es: Sequence[float], p: float) -> float:
    total = math.fsum(r / e for r, v, e in zip(rets, var, es, strict=True) if -r > v)
    return total / (len(rets) * p) + 1.0


def acerbi_szekely_z1(
    returns: Sequence[float | None], var: Sequence[float | None], es: Sequence[float | None]
) -> float:
    """Acerbi-Szekely (2014) ``Z1``: mean over the violations of ``return / es``, plus 1.

    It tests the size of the losses beyond VaR given that VaR is right, and does not react to
    the number of violations.  Raises ``ValueError`` when there is no violation.
    """
    rets, f = _aligned(returns, var=var, es=es)
    z = _z1(rets, f["var"], f["es"])
    if z is None:
        raise ValueError("returns has no violation of var; Z1 is undefined")
    return z


def acerbi_szekely_z2(
    returns: Sequence[float | None],
    var: Sequence[float | None],
    es: Sequence[float | None],
    level: float,
) -> float:
    """Acerbi-Szekely (2014) ``Z2``: ``sum over violations of return / (n (1-level) es) + 1``.

    It reacts to both the number and the size of the violations.  With no violation it equals
    1.  Acerbi and Szekely (2014, Table 4) report 5% and 0.01% significance thresholds of
    -0.70 and -1.8 for Gaussian returns centred at zero with 250 periods at 97.5%, and -0.82
    and -4.4 for a Student-t with 3 degrees of freedom.
    """
    p = 1.0 - _check_level(level)
    rets, f = _aligned(returns, var=var, es=es)
    return _z2(rets, f["var"], f["es"], p)


def _innovation_sampler(
    sigma: list[float], mean: float, innovations: str, df: float | None
) -> Sampler:
    if innovations == "normal":
        if df is not None:
            raise ValueError("df is only used with innovations='t'")

        def draw(rng: random.Random) -> list[float]:
            return [mean + s * rng.gauss(0.0, 1.0) for s in sigma]

        return draw
    if innovations != "t":
        raise ValueError("innovations must be 'normal' or 't'")
    if df is None or isinstance(df, bool) or not math.isfinite(df) or df <= 2.0:
        raise ValueError("df must be a finite number greater than 2 for innovations='t'")
    scale = math.sqrt((df - 2.0) / df)
    half = 0.5 * df

    def draw_t(rng: random.Random) -> list[float]:
        return [
            mean + s * scale * rng.gauss(0.0, 1.0) / math.sqrt(rng.gammavariate(half, 2.0) / df)
            for s in sigma
        ]

    return draw_t


def acerbi_szekely_test(
    returns: Sequence[float | None],
    var: Sequence[float | None],
    es: Sequence[float | None],
    level: float,
    *,
    statistic: Literal["z1", "z2"] = "z2",
    sampler: Sampler | None = None,
    sigma: Sequence[float | None] | None = None,
    mean: float = 0.0,
    innovations: Literal["normal", "t"] = "normal",
    df: float | None = None,
    n_sims: int = 1000,
    seed: int = 0,
) -> ESBacktest:
    """Acerbi-Szekely ``Z1`` or ``Z2`` with a p-value simulated under the forecasting model.

    The model is given in one of two ways.  ``sampler(rng)`` returns one simulated path of
    returns, one value per scored period in order, drawn with the ``random.Random`` it
    receives.  Or ``sigma`` gives the forecast volatility of each period (aligned with
    ``returns``; periods where it is ``None`` are skipped) and returns are simulated as
    ``mean + sigma_t * e_t`` with ``e_t`` standard normal or Student-t with ``df > 2`` degrees
    of freedom scaled to unit variance.  The ``var`` and ``es`` forecasts are held fixed across
    simulations, so they must be the quantile and tail mean of the same model for the test to
    have the right size.

    The p-value is ``(1 + #{Z_sim <= Z}) / (M + 1)``: small values say that the realised tail
    losses are worse than the model allows.  For ``z1`` simulated paths without a violation are
    dropped and ``M`` is the number of paths kept; ``ValueError`` if none is left or if the
    observed sample has no violation.
    """
    p = 1.0 - _check_level(level)
    if statistic not in ("z1", "z2"):
        raise ValueError("statistic must be 'z1' or 'z2'")
    sims = int_at_least(n_sims, "n_sims", 10)
    if (sampler is None) == (sigma is None):
        raise ValueError("give exactly one of sampler and sigma")
    if isinstance(mean, bool) or not isinstance(mean, int | float) or not math.isfinite(mean):
        raise ValueError("mean must be a finite number")
    rets, f = _aligned(returns, var=var, es=es, sigma=sigma)
    draw = sampler or _innovation_sampler(f["sigma"], float(mean), innovations, df)
    v, e = f["var"], f["es"]
    n = len(rets)
    violations = sum(1 for r, q in zip(rets, v, strict=True) if -r > q)
    if statistic == "z1":
        observed = _z1(rets, v, e)
        if observed is None:
            raise ValueError("returns has no violation of var; Z1 is undefined")
    else:
        observed = _z2(rets, v, e, p)
    rng = random.Random(seed)
    below = used = 0
    for _ in range(sims):
        path = draw(rng)
        if len(path) != n:
            raise ValueError(f"sampler must return {n} values (one per scored period)")
        z = _z1(path, v, e) if statistic == "z1" else _z2(path, v, e, p)
        if z is None:
            continue
        used += 1
        below += z <= observed
    if used == 0:
        raise ValueError("no simulated path has a violation; Z1 cannot be tested")
    return ESBacktest(statistic, observed, (1 + below) / (used + 1), n, violations, used)


def _t_ratio(values: Sequence[float]) -> float:
    n = len(values)
    m = math.fsum(values) / n
    var = math.fsum((x - m) ** 2 for x in values) / (n - 1)
    if var <= 0.0:
        return math.inf if m > 0.0 else -math.inf if m < 0.0 else 0.0
    return m / math.sqrt(var / n)


def mcneil_frey_test(
    returns: Sequence[float | None],
    var: Sequence[float | None],
    es: Sequence[float | None],
    *,
    sigma: Sequence[float | None] | None = None,
    n_boot: int = 2000,
    seed: int = 0,
) -> McNeilFreyTest:
    """McNeil-Frey (2000) test that exceedance residuals have mean zero.

    On each violation the residual is ``(-return - es) / sigma``; ``sigma`` is the forecast
    volatility of the period (aligned with ``returns``) and defaults to 1, which is only right
    when volatility is constant.  The null is mean 0 and the alternative a positive mean (ES
    understated).  The p-value is a bootstrap-t p-value: centre the residuals, resample them
    with replacement and count the resampled t-ratios at or above the observed one,
    ``(1 + count) / (n_boot + 1)``.

    :func:`vietquant.stats.bootstrap.bootstrap_pvalue` is a two-sided percentile test of the
    mean; this one is one-sided and studentised, so it has its own loop.
    Needs at least two violations with residuals that are not all equal.
    """
    boots = int_at_least(n_boot, "n_boot", 10)
    rets, f = _aligned(returns, var=var, es=es, sigma=sigma)
    scale = f.get("sigma", [1.0] * len(rets))
    resid = [
        (-r - e) / s for r, v, e, s in zip(rets, f["var"], f["es"], scale, strict=True) if -r > v
    ]
    k = len(resid)
    if k < 2:
        raise ValueError("returns needs at least two violations of var for the McNeil-Frey test")
    mean = math.fsum(resid) / k
    centred = [x - mean for x in resid]
    if max(centred) - min(centred) <= 0.0:
        raise ValueError("the exceedance residuals of returns are all equal; no test is possible")
    observed = _t_ratio(resid)
    rng = random.Random(seed)
    count = sum(1 for _ in range(boots) if _t_ratio(rng.choices(centred, k=k)) >= observed)
    return McNeilFreyTest(mean, observed, (1 + count) / (boots + 1), k, boots)


# --------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class BacktestReport:
    """Result of :func:`backtest_report`.

    ``counts`` and ``traffic_light`` are always present.  Each test field is ``None`` when the
    test does not apply to the sample; ``skipped`` lists ``(test, reason)`` for those.  ``z1``,
    ``z2`` and ``mcneil_frey`` need ``es``; ``z1`` and ``z2`` also need a model.
    """

    level: float
    counts: ViolationCount
    traffic_light: TrafficLight
    pof: CoverageTest
    tuff: CoverageTest | None
    conditional_coverage: ConditionalCoverageTest
    duration: DurationTest | None
    dynamic_quantile: CoverageTest | None
    z1: ESBacktest | None
    z2: ESBacktest | None
    mcneil_frey: McNeilFreyTest | None
    skipped: tuple[tuple[str, str], ...]

    def rows(self) -> list[tuple[str, float, float | None, str]]:
        """Table rows ``(test, statistic, p-value, detail)``, one per test that ran.

        The traffic-light row has the cumulative binomial probability as its statistic and no
        p-value.
        """
        c, tl, cc = self.counts, self.traffic_light, self.conditional_coverage
        ind = cc.independence
        out: list[tuple[str, float, float | None, str]] = [
            (
                "violations",
                float(c.violations),
                None,
                f"n={c.n}, expected={c.expected:.2f}, rate={c.rate:.4f}",
            ),
            (
                "basel_traffic_light",
                tl.cumulative_probability,
                None,
                f"zone={tl.zone}, yellow from {tl.yellow_start}, red from {tl.red_start}",
            ),
            ("kupiec_pof", self.pof.statistic, self.pof.pvalue, "chi2(1)"),
        ]
        if self.tuff is not None:
            out.append(("kupiec_tuff", self.tuff.statistic, self.tuff.pvalue, "chi2(1)"))
        out.append(
            (
                "christoffersen_independence",
                cc.lr_ind,
                cc.pvalue_ind,
                f"chi2(1), n00={ind.n00}, n01={ind.n01}, n10={ind.n10}, n11={ind.n11}",
            )
        )
        out.append(
            (
                "christoffersen_conditional_coverage",
                cc.lr_cc,
                cc.pvalue_cc,
                f"chi2(2), pof={cc.pof}",
            )
        )
        if self.duration is not None:
            d = self.duration
            out.append(
                (
                    "christoffersen_pelletier_duration",
                    d.statistic,
                    d.pvalue,
                    f"chi2(1), b={d.b:.4f}",
                )
            )
        if self.dynamic_quantile is not None:
            dq = self.dynamic_quantile
            out.append(("dynamic_quantile", dq.statistic, dq.pvalue, f"chi2({dq.df})"))
        for es_test in (self.z1, self.z2):
            if es_test is not None:
                out.append(
                    (
                        f"acerbi_szekely_{es_test.statistic}",
                        es_test.value,
                        es_test.pvalue,
                        f"simulated, {es_test.n_sims} paths",
                    )
                )
        if self.mcneil_frey is not None:
            mf = self.mcneil_frey
            out.append(
                (
                    "mcneil_frey",
                    mf.statistic,
                    mf.pvalue,
                    f"bootstrap-t, {mf.n_exceedances} exceedances, mean={mf.mean_residual:.4f}",
                )
            )
        return out


def backtest_report(
    returns: Sequence[float | None],
    var: Sequence[float | None],
    level: float,
    *,
    es: Sequence[float | None] | None = None,
    sampler: Sampler | None = None,
    sigma: Sequence[float | None] | None = None,
    mean: float = 0.0,
    innovations: Literal["normal", "t"] = "normal",
    df: float | None = None,
    dq_lags: int = 4,
    n_sims: int = 1000,
    n_boot: int = 2000,
    seed: int = 0,
    forecasts_through_t: bool = False,
) -> BacktestReport:
    """Run every backtest that applies to the sample and collect the results.

    With ``forecasts_through_t=True`` every forecast series (``var``, ``es``, ``sigma``) was
    made with data through its own index and is paired with the next period's return (see
    :func:`align_forecasts`); the default expects forecasts made before the period they score.

    Always: violation counts, the Basel traffic light, Kupiec POF and Christoffersen
    conditional coverage (``pof="transitions"``).  With at least one violation: Kupiec TUFF.
    With at least two complete durations and a fitted shape inside its search range: the
    duration test.  The DQ test runs when its regression is not
    collinear.  With ``es``: McNeil-Frey (at least two violations; residuals scaled by ``sigma``
    when given).  With ``es`` and a model (``sampler`` or ``sigma``, as in
    :func:`acerbi_szekely_test`): ``Z2``, and ``Z1`` when there is a violation.  Tests that do
    not apply are ``None`` in the report and named in ``skipped``.

    The report runs several tests on one sample; the p-values are not adjusted for that.
    """
    lv = _check_level(level)
    if sampler is not None and sigma is not None:
        raise ValueError("give at most one of sampler and sigma")
    if es is None and sampler is not None:
        raise ValueError("sampler is only used with es")
    int_at_least(dq_lags, "dq_lags", 0)
    if forecasts_through_t:
        scored, var = align_forecasts(returns, var)
        es = None if es is None else align_forecasts(returns, es)[1]
        sigma = None if sigma is None else align_forecasts(returns, sigma)[1]
        returns = scored
    rets, f = _aligned(returns, 2, var=var, es=es, sigma=sigma)
    v = f["var"]
    e, s = f.get("es"), f.get("sigma")
    hits = [1 if -r > q else 0 for r, q in zip(rets, v, strict=True)]
    n, x = len(hits), sum(hits)
    skipped: list[tuple[str, str]] = []

    tuff = kupiec_tuff(hits.index(1) + 1, lv) if x else None
    if tuff is None:
        skipped.append(("kupiec_tuff", "no violation"))
    duration = None
    if x >= 2:
        try:
            duration = christoffersen_pelletier_duration(hits)
        except ValueError as exc:
            skipped.append(("christoffersen_pelletier_duration", str(exc)))
    else:
        skipped.append(("christoffersen_pelletier_duration", "fewer than two violations"))
    try:
        dq = dynamic_quantile_test(rets, v, lv, lags=dq_lags)
    except ValueError as exc:
        dq = None
        skipped.append(("dynamic_quantile", str(exc)))

    z1 = z2 = mf = None
    if e is None:
        skipped.append(("expected_shortfall_tests", "no es forecasts"))
    else:
        if x >= 2:
            try:
                mf = mcneil_frey_test(rets, v, e, sigma=s, n_boot=n_boot, seed=seed)
            except ValueError as exc:
                skipped.append(("mcneil_frey", str(exc)))
        else:
            skipped.append(("mcneil_frey", "fewer than two violations"))
        if sampler is None and s is None:
            skipped.append(("acerbi_szekely", "no model: give sampler or sigma"))
        else:
            z2 = acerbi_szekely_test(
                rets,
                v,
                e,
                lv,
                statistic="z2",
                sampler=sampler,
                sigma=s,
                mean=mean,
                innovations=innovations,
                df=df,
                n_sims=n_sims,
                seed=seed,
            )
            if x:
                try:
                    z1 = acerbi_szekely_test(
                        rets,
                        v,
                        e,
                        lv,
                        statistic="z1",
                        sampler=sampler,
                        sigma=s,
                        mean=mean,
                        innovations=innovations,
                        df=df,
                        n_sims=n_sims,
                        seed=seed,
                    )
                except ValueError as exc:
                    skipped.append(("acerbi_szekely_z1", str(exc)))
            else:
                skipped.append(("acerbi_szekely_z1", "no violation"))
    return BacktestReport(
        lv,
        ViolationCount(n, x, x / n, 1.0 - lv, n * (1.0 - lv)),
        basel_traffic_light(x, n, lv),
        kupiec_pof(x, n, lv),
        tuff,
        christoffersen_conditional_coverage(hits, lv),
        duration,
        dq,
        z1,
        z2,
        mf,
        tuple(skipped),
    )
