"""Regression-based performance attribution, style analysis and replication (stdlib only).

Sources
-------
* Newey & West (1987), *Econometrica* 55(3):703-708 (Bartlett-kernel HAC covariance); Newey &
  West (1994), *Rev. Economic Studies* 61(4):631-653 (automatic bandwidth selection; the
  preliminary lag ``floor(4 (T/100)^(2/9))`` of that procedure is the common rule of thumb).
* Treynor & Mazuy (1966), *Harvard Business Review* 44(4):131-136; Henriksson & Merton (1981),
  *J. Business* 54(4):513-533 (market-timing regressions).
* Sharpe (1992), "Asset allocation: management style and performance measurement", *J. Portfolio
  Management* 18(2):7-19 (returns-based style analysis).
* Fung & Hsieh (2001), *Rev. Financial Studies* 14(2):313-341 and (2004), *Financial Analysts
  Journal* 60(5):65-80 (seven-factor model; look-back straddles).
* Brinson & Fachler (1985), "Measuring non-US equity portfolio performance", *J. Portfolio
  Management* 11(3):73-76; Brinson, Hood & Beebower (1986), *Financial Analysts Journal*
  42(4):39-44; Carino (1999), *J. Performance Measurement* 3(4):5-14 and Menchero (2000),
  *J. Performance Measurement* 5(1):36-42 (multi-period linking).
* Hasanhodzic & Lo (2007), "Can hedge-fund returns be replicated?: the linear case", *J.
  Investment Management* 5(2):5-45.

Conventions
-----------
Series are ``list[float]`` of simple periodic returns, oldest first; factor panels are
``dict[str, list[float]]`` of equal length.  Use *excess* returns (over the risk-free rate) in the
timing and Fung-Hsieh regressions; the ``risk_free`` argument subtracts it for you.  Regression
standard errors are Newey-West HAC with an explicit ``lags`` (never chosen silently): ``lags=0``
is White's heteroskedasticity-consistent estimator.  No small-sample correction by default,
matching R ``sandwich::NeweyWest(adjust=FALSE)`` and statsmodels ``cov_type="HAC"``.

Causality: regression and style functions are whole-sample estimators (look-ahead if the result
is used to act inside the sample).  ``rolling_style`` and ``rolling_clone`` are causal: the value
at ``t`` uses data through ``t`` (clone: returns through ``t-1``, factors through ``t``).
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from vietquant.numerics import LinAlgError, inv, lstsq
from vietquant.portfolio._qp import solve_qp
from vietquant.stats.distributions import t_sf

__all__ = [
    "FUNG_HSIEH_FACTORS",
    "BrinsonResult",
    "BrinsonRow",
    "CloneDiagnostics",
    "CloneResult",
    "LinkedAttribution",
    "RegressionResult",
    "StyleInterval",
    "StyleResult",
    "alpha_beta_hac",
    "brinson_fachler",
    "clone_diagnostics",
    "credit_spread_changes",
    "fung_hsieh_regression",
    "henriksson_merton",
    "link_attribution",
    "lookback_straddle_payoff",
    "lookback_straddle_payoffs",
    "newey_west_lag",
    "ols_hac",
    "rolling_clone",
    "rolling_style",
    "style_analysis",
    "style_confidence_intervals",
    "treynor_mazuy",
    "yield_changes",
]

FUNG_HSIEH_FACTORS: tuple[str, ...] = (
    "PTFSBD",  # trend-following (look-back straddle) bond factor
    "PTFSFX",  # trend-following currency factor
    "PTFSCOM",  # trend-following commodity factor
    "SNPMRF",  # S&P 500 total return minus risk-free
    "SCMLC",  # size spread (Russell 2000 minus S&P 500 total return; originally Wilshire)
    "BD10RET",  # CHANGE in the 10-year constant-maturity Treasury yield (not a return)
    "BAAMTSY",  # CHANGE in (Moody's Baa yield minus 10-year Treasury yield) (not a return)
)
"""Column names of David Hsieh's data library for the seven Fung-Hsieh factors (labels only)."""


# --------------------------------------------------------------------------- helpers


def _series(values: Sequence[float], name: str) -> list[float]:
    out = [float(v) for v in values]
    for v in out:
        if not math.isfinite(v):
            raise ValueError(f"{name} must be finite")
    return out


def _panel(
    factors: Mapping[str, Sequence[float]], n: int, name: str = "factors"
) -> dict[str, list[float]]:
    if not factors:
        raise ValueError(f"{name} must not be empty")
    out: dict[str, list[float]] = {}
    for key, col in factors.items():
        out[key] = _series(col, f"{name}[{key!r}]")
        if len(out[key]) != n:
            raise ValueError(f"{name}[{key!r}] must have the same length as returns ({n})")
    return out


def _sub_rf(values: list[float], risk_free: float | Sequence[float], name: str) -> list[float]:
    if isinstance(risk_free, int | float):
        return [v - float(risk_free) for v in values]
    if len(risk_free) != len(values):
        raise ValueError(f"{name}: risk_free must be a scalar or match the series length")
    return [v - float(f) for v, f in zip(values, risk_free, strict=True)]


# --------------------------------------------------------------------------- HAC regression


def newey_west_lag(n_obs: int, rule: Literal["nw1994", "stock_watson"] = "nw1994") -> int:
    """Rule-of-thumb Bartlett lag: ``floor(4 (T/100)^(2/9))`` (the preliminary lag of the
    Newey-West 1994 procedure; default of statsmodels ``cov_hac``) or
    ``floor(0.75 T^(1/3))`` (Stock-Watson / Wooldridge).  A helper only: pass the result as
    ``lags=`` explicitly, because the HAC t-statistic depends strongly on the lag."""
    if not isinstance(n_obs, int) or n_obs < 2:
        raise ValueError("n_obs must be an integer >= 2")
    if rule == "nw1994":
        return int(math.floor(4.0 * (n_obs / 100.0) ** (2.0 / 9.0)))
    if rule == "stock_watson":
        return int(math.floor(0.75 * n_obs ** (1.0 / 3.0)))
    raise ValueError("rule must be 'nw1994' or 'stock_watson'")


@dataclass(frozen=True)
class RegressionResult:
    """OLS fit with Newey-West HAC inference.

    ``std_errors``/``t_stats``/``p_values`` are HAC (``lags`` Bartlett lags; 0 = White); two-sided
    p-values use Student-t with ``n_obs - k`` degrees of freedom.  ``ols_std_errors`` are the
    classical homoskedastic errors.  ``covariance`` is the HAC covariance of the coefficients.
    """

    names: tuple[str, ...]
    coefficients: tuple[float, ...]
    std_errors: tuple[float, ...]
    t_stats: tuple[float, ...]
    p_values: tuple[float, ...]
    ols_std_errors: tuple[float, ...]
    covariance: tuple[tuple[float, ...], ...]
    lags: int
    r_squared: float
    adj_r_squared: float
    n_obs: int
    residuals: tuple[float, ...]

    def coef(self, name: str) -> float:
        return self.coefficients[self.names.index(name)]

    def se(self, name: str) -> float:
        return self.std_errors[self.names.index(name)]

    def t(self, name: str) -> float:
        return self.t_stats[self.names.index(name)]

    def as_dict(self) -> dict[str, float]:
        return dict(zip(self.names, self.coefficients, strict=True))


def ols_hac(
    y: Sequence[float],
    regressors: Mapping[str, Sequence[float]],
    *,
    lags: int,
    intercept: bool = True,
    small_sample: bool = False,
) -> RegressionResult:
    """OLS of ``y`` on named regressors with Newey-West (Bartlett) HAC standard errors.

    ``meat = G0 + sum_{l=1..lags} (1 - l/(lags+1)) (G_l + G_l')`` with
    ``G_l = sum_t u_t u_{t-l} x_t x_{t-l}'`` and ``cov = (X'X)^-1 meat (X'X)^-1``.  ``lags`` is
    required and explicit; ``small_sample=True`` multiplies the covariance by ``n/(n-k)``
    (statsmodels ``use_correction``).  ``regressors`` may be empty when ``intercept`` is true (HAC
    inference for a mean).  An ``alpha`` column named ``"alpha"`` is prepended when
    ``intercept`` is true.
    """
    yv = _series(y, "y")
    n = len(yv)
    cols = _panel(regressors, n, "regressors") if regressors else {}
    if not cols and not intercept:
        raise ValueError("need at least one regressor or an intercept")
    if "alpha" in cols and intercept:
        raise ValueError("a regressor is named 'alpha' but intercept=True would reuse the name")
    names = (["alpha"] if intercept else []) + list(cols)
    k = len(names)
    if not isinstance(lags, int) or isinstance(lags, bool) or lags < 0:
        raise ValueError("lags must be a non-negative integer")
    if n <= k:
        raise ValueError(f"need more than {k} observations, got {n}")
    if lags >= n:
        raise ValueError("lags must be smaller than the number of observations")
    x = [([1.0] if intercept else []) + [cols[c][t] for c in cols] for t in range(n)]
    try:
        beta = lstsq(x, yv)
    except LinAlgError as exc:
        raise ValueError(f"regressors are collinear: {exc}") from exc
    u = [yv[t] - math.fsum(x[t][j] * beta[j] for j in range(k)) for t in range(n)]
    xtx = [[math.fsum(x[t][i] * x[t][j] for t in range(n)) for j in range(k)] for i in range(k)]
    bread = inv(xtx)
    xu = [[x[t][j] * u[t] for j in range(k)] for t in range(n)]
    meat = [[math.fsum(xu[t][i] * xu[t][j] for t in range(n)) for j in range(k)] for i in range(k)]
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1.0)
        for i in range(k):
            for j in range(k):
                g = math.fsum(
                    xu[t][i] * xu[t - lag][j] + xu[t - lag][i] * xu[t][j] for t in range(lag, n)
                )
                meat[i][j] += w * g
    scale = n / (n - k) if small_sample else 1.0
    tmp = [
        [math.fsum(bread[i][m] * meat[m][j] for m in range(k)) for j in range(k)] for i in range(k)
    ]
    cov = [
        [scale * math.fsum(tmp[i][m] * bread[m][j] for m in range(k)) for j in range(k)]
        for i in range(k)
    ]
    sse = math.fsum(v * v for v in u)
    s2 = sse / (n - k)
    ols_se = tuple(math.sqrt(max(s2 * bread[j][j], 0.0)) for j in range(k))
    se = tuple(math.sqrt(max(cov[j][j], 0.0)) for j in range(k))
    t_stats = tuple(beta[j] / se[j] if se[j] > 0.0 else math.nan for j in range(k))
    p_vals = tuple(2.0 * t_sf(abs(t), n - k) if math.isfinite(t) else math.nan for t in t_stats)
    if intercept:
        mean_y = math.fsum(yv) / n
        sst = math.fsum((v - mean_y) ** 2 for v in yv)
    else:
        sst = math.fsum(v * v for v in yv)
    r2 = 1.0 - sse / sst if sst > 0.0 else math.nan
    dof_den = n - 1 if intercept else n
    adj = 1.0 - (1.0 - r2) * dof_den / (n - k) if math.isfinite(r2) else math.nan
    return RegressionResult(
        names=tuple(names),
        coefficients=tuple(beta),
        std_errors=se,
        t_stats=t_stats,
        p_values=p_vals,
        ols_std_errors=ols_se,
        covariance=tuple(tuple(r) for r in cov),
        lags=lags,
        r_squared=r2,
        adj_r_squared=adj,
        n_obs=n,
        residuals=tuple(u),
    )


def alpha_beta_hac(
    returns: Sequence[float],
    benchmark: Sequence[float],
    *,
    lags: int,
    risk_free: float | Sequence[float] = 0.0,
) -> RegressionResult:
    """CAPM regression ``r - rf = alpha + beta (b - rf) + e`` with HAC errors.

    ``alpha`` is per period (multiply by periods per year to annualise, as
    :func:`vietquant.analytics.beta_alpha` does).  Both series are simple returns.
    """
    r = _series(returns, "returns")
    b = _series(benchmark, "benchmark")
    if len(r) != len(b):
        raise ValueError("returns and benchmark must have equal length")
    return ols_hac(
        _sub_rf(r, risk_free, "returns"), {"beta": _sub_rf(b, risk_free, "benchmark")}, lags=lags
    )


# --------------------------------------------------------------------------- market timing


def treynor_mazuy(
    returns: Sequence[float],
    market: Sequence[float],
    *,
    lags: int,
    risk_free: float | Sequence[float] = 0.0,
) -> RegressionResult:
    """Treynor-Mazuy: ``rp - rf = a + b (rm - rf) + c (rm - rf)^2``; ``c > 0`` indicates timing.

    Names ``alpha, beta, gamma`` (``gamma`` is ``c``).  Meaningful on excess returns only.
    """
    r = _series(returns, "returns")
    m = _series(market, "market")
    if len(r) != len(m):
        raise ValueError("returns and market must have equal length")
    xr = _sub_rf(m, risk_free, "market")
    return ols_hac(
        _sub_rf(r, risk_free, "returns"), {"beta": xr, "gamma": [v * v for v in xr]}, lags=lags
    )


def henriksson_merton(
    returns: Sequence[float],
    market: Sequence[float],
    *,
    lags: int,
    risk_free: float | Sequence[float] = 0.0,
) -> RegressionResult:
    """Henriksson-Merton: ``rp - rf = a + b (rm - rf) + c max(0, -(rm - rf))``; ``c > 0`` = timing.

    ``c`` is the (put-option-like) extra beta in down markets, so a successful timer has a
    *positive* ``gamma`` here (lower beta when the market falls).  Names ``alpha, beta, gamma``.
    """
    r = _series(returns, "returns")
    m = _series(market, "market")
    if len(r) != len(m):
        raise ValueError("returns and market must have equal length")
    xr = _sub_rf(m, risk_free, "market")
    return ols_hac(
        _sub_rf(r, risk_free, "returns"),
        {"beta": xr, "gamma": [max(0.0, -v) for v in xr]},
        lags=lags,
    )


# --------------------------------------------------------------------------- style analysis


@dataclass(frozen=True)
class StyleResult:
    """Sharpe (1992) style weights.

    ``r_squared = 1 - Var(e)/Var(R)`` (sample variances); ``residual_std`` is the per-period
    standard deviation of the residual ``e = R - sum(w F)``; ``kkt`` the QP optimality residual.
    """

    weights: dict[str, float]
    r_squared: float
    residual_std: float
    residuals: tuple[float, ...]
    converged: bool
    kkt: float
    n_obs: int


def _style_solve(
    r: Sequence[float],
    cols: list[list[float]],
    names: list[str],
    lower: float,
    upper: float,
    budget: float,
) -> StyleResult:
    n, k = len(r), len(cols)
    h = [
        [math.fsum(cols[i][t] * cols[j][t] for t in range(n)) / n for j in range(k)]
        for i in range(k)
    ]
    c = [math.fsum(cols[i][t] * r[t] for t in range(n)) / n for i in range(k)]
    qp = solve_qp(h, c, [lower] * k, [upper] * k, budget=budget, tol=1e-12)
    w = list(qp.x)
    e = [r[t] - math.fsum(w[j] * cols[j][t] for j in range(k)) for t in range(n)]
    me = math.fsum(e) / n
    mr = math.fsum(r) / n
    ve = math.fsum((v - me) ** 2 for v in e) / (n - 1)
    vr = math.fsum((v - mr) ** 2 for v in r) / (n - 1)
    r2 = 1.0 - ve / vr if vr > 0.0 else math.nan
    return StyleResult(
        weights=dict(zip(names, w, strict=True)),
        r_squared=r2,
        residual_std=math.sqrt(ve),
        residuals=tuple(e),
        converged=bool(qp.converged),
        kkt=float(qp.kkt),
        n_obs=n,
    )


def style_analysis(
    returns: Sequence[float],
    factors: Mapping[str, Sequence[float]],
    *,
    lower: float = 0.0,
    upper: float = 1.0,
    budget: float = 1.0,
) -> StyleResult:
    """Returns-based style analysis (Sharpe 1992).

    ``min_w sum_t (R_t - sum_j w_j F_jt)^2`` s.t. ``sum w = budget`` and ``lower <= w_j <= upper``
    (no intercept, long-only, fully invested by default).

    Solved with :func:`vietquant.portfolio._qp.solve_qp`.  Corner solutions are common; quantify
    them with :func:`style_confidence_intervals`.  Whole-sample estimate (look-ahead).
    """
    r = _series(returns, "returns")
    panel = _panel(factors, len(r))
    if len(r) < len(panel) + 2:
        raise ValueError("need at least len(factors) + 2 observations")
    if not lower <= upper:
        raise ValueError("lower must not exceed upper")
    if lower * len(panel) > budget + 1e-12 or upper * len(panel) < budget - 1e-12:
        raise ValueError("bounds are infeasible for the budget")
    return _style_solve(r, list(panel.values()), list(panel), lower, upper, budget)


def rolling_style(
    returns: Sequence[float],
    factors: Mapping[str, Sequence[float]],
    window: int,
    *,
    lower: float = 0.0,
    upper: float = 1.0,
    budget: float = 1.0,
) -> list[StyleResult | None]:
    """Style analysis on each trailing window; ``None`` for the first ``window - 1`` dates.

    The entry at ``t`` uses observations ``t-window+1 .. t`` only (causal).
    """
    r = _series(returns, "returns")
    panel = _panel(factors, len(r))
    if window < len(panel) + 2:
        raise ValueError("window must be at least len(factors) + 2")
    names = list(panel)
    out: list[StyleResult | None] = []
    for t in range(len(r)):
        if t + 1 < window:
            out.append(None)
            continue
        lo = t + 1 - window
        out.append(
            _style_solve(
                r[lo : t + 1], [panel[nm][lo : t + 1] for nm in names], names, lower, upper, budget
            )
        )
    return out


@dataclass(frozen=True)
class StyleInterval:
    """Bootstrap summary of one style weight: point estimate, percentile CI, bootstrap SE."""

    weight: float
    lower: float
    upper: float
    std_error: float


def style_confidence_intervals(
    returns: Sequence[float],
    factors: Mapping[str, Sequence[float]],
    *,
    n_boot: int = 200,
    level: float = 0.95,
    block_length: int = 1,
    seed: int = 0,
    lower: float = 0.0,
    upper: float = 1.0,
    budget: float = 1.0,
) -> dict[str, StyleInterval]:
    """Percentile bootstrap CIs for the style weights (seeded; moving blocks if ``block_length>1``).

    Whole rows ``(R_t, F_t)`` are resampled so cross-correlation is preserved; each replication
    re-solves the constrained QP.  ``level`` is the two-sided coverage.
    """
    r = _series(returns, "returns")
    panel = _panel(factors, len(r))
    n = len(r)
    if not 0.0 < level < 1.0:
        raise ValueError("level must be in (0, 1)")
    if n_boot < 20:
        raise ValueError("n_boot must be at least 20")
    if not 1 <= block_length <= n:
        raise ValueError("block_length must be in [1, len(returns)]")
    base = style_analysis(r, panel, lower=lower, upper=upper, budget=budget)
    names = list(panel)
    rng = random.Random(seed)
    draws: dict[str, list[float]] = {nm: [] for nm in names}
    n_blocks = -(-n // block_length)
    for _ in range(n_boot):
        idx: list[int] = []
        for _b in range(n_blocks):
            s = rng.randrange(0, n - block_length + 1)
            idx.extend(range(s, s + block_length))
        idx = idx[:n]
        res = _style_solve(
            [r[i] for i in idx],
            [[panel[nm][i] for i in idx] for nm in names],
            names,
            lower,
            upper,
            budget,
        )
        for nm in names:
            draws[nm].append(res.weights[nm])
    out: dict[str, StyleInterval] = {}
    tail = (1.0 - level) / 2.0
    for nm in names:
        v = sorted(draws[nm])
        m = math.fsum(v) / len(v)
        sd = math.sqrt(math.fsum((x - m) ** 2 for x in v) / (len(v) - 1))
        lo = v[min(len(v) - 1, int(math.floor(tail * len(v))))]
        hi = v[max(0, min(len(v) - 1, int(math.ceil((1.0 - tail) * len(v))) - 1))]
        out[nm] = StyleInterval(base.weights[nm], lo, hi, sd)
    return out


# --------------------------------------------------------------------------- Fung-Hsieh


def yield_changes(levels: Sequence[float]) -> list[float]:
    """First differences of a yield level series (same units as the input; one element shorter).

    Fung-Hsieh bond (``BD10RET``) and credit (``BAAMTSY``) factors are CHANGES in the 10-year
    Treasury yield and in the Baa-Treasury spread, not returns.  Use this on month-end yields.
    """
    v = _series(levels, "levels")
    if len(v) < 2:
        raise ValueError("levels needs at least two observations")
    return [v[i] - v[i - 1] for i in range(1, len(v))]


def credit_spread_changes(
    baa_yield: Sequence[float], treasury_yield: Sequence[float]
) -> list[float]:
    """Changes in ``baa_yield - treasury_yield`` (see :func:`yield_changes`)."""
    a = _series(baa_yield, "baa_yield")
    b = _series(treasury_yield, "treasury_yield")
    if len(a) != len(b):
        raise ValueError("baa_yield and treasury_yield must have equal length")
    return yield_changes([x - y for x, y in zip(a, b, strict=True)])


def lookback_straddle_payoff(prices: Sequence[float]) -> float:
    """Payoff of a look-back straddle over the path: ``max(S) - min(S)``.

    ``(S_max - S_T) + (S_T - S_min)``: a look-back call plus a look-back put struck at the
    extremes.  Fung & Hsieh's trend-following factors are rolled, priced versions of this payoff
    (the library supplies the returns; this function is for building them from your own paths).
    """
    p = _series(prices, "prices")
    if len(p) < 2:
        raise ValueError("prices needs at least two observations")
    return max(p) - min(p)


def lookback_straddle_payoffs(
    prices: Sequence[float], window: int, *, relative: bool = True
) -> list[float]:
    """Payoffs over consecutive periods of ``window`` price steps (period ``k`` covers
    ``prices[k*window .. (k+1)*window]``, sharing end points).  ``relative`` divides by the
    period's starting price (a return-like number, premium not subtracted).  Trailing steps that
    do not fill a period are dropped."""
    p = _series(prices, "prices")
    if window < 1:
        raise ValueError("window must be positive")
    out: list[float] = []
    for start in range(0, len(p) - window, window):
        seg = p[start : start + window + 1]
        pay = max(seg) - min(seg)
        if relative:
            if seg[0] <= 0.0:
                raise ValueError("prices must be positive for relative payoffs")
            pay /= seg[0]
        out.append(pay)
    return out


def fung_hsieh_regression(
    returns: Sequence[float],
    factors: Mapping[str, Sequence[float]],
    *,
    lags: int,
    risk_free: float | Sequence[float] = 0.0,
    factor_names: Sequence[str] = FUNG_HSIEH_FACTORS,
) -> RegressionResult:
    """Fung-Hsieh seven-factor regression of fund excess returns on user-supplied factors.

    ``factors`` must contain every name in ``factor_names`` (default :data:`FUNG_HSIEH_FACTORS`;
    pass an extended tuple for the eighth emerging-markets factor).  Factor data is NOT bundled
    (licence): supply your own series.  The bond and credit factors are changes in yield levels,
    not returns - build them with :func:`yield_changes` / :func:`credit_spread_changes`; the
    equity factor must already be in excess of the risk-free rate.  ``risk_free`` is subtracted
    from the fund return only.  Result names are ``alpha`` then ``factor_names``.
    """
    r = _series(returns, "returns")
    missing = [nm for nm in factor_names if nm not in factors]
    if missing:
        raise ValueError(f"factors is missing {missing}")
    panel = _panel({nm: factors[nm] for nm in factor_names}, len(r))
    return ols_hac(_sub_rf(r, risk_free, "returns"), panel, lags=lags)


# --------------------------------------------------------------------------- Brinson-Fachler


@dataclass(frozen=True)
class BrinsonRow:
    """Attribution of one segment (single period or linked)."""

    segment: str
    allocation: float
    selection: float
    interaction: float

    @property
    def total(self) -> float:
        return self.allocation + self.selection + self.interaction


@dataclass(frozen=True)
class BrinsonResult:
    """Single-period Brinson attribution; ``active = portfolio_return - benchmark_return`` equals
    ``allocation + selection + interaction`` exactly."""

    rows: tuple[BrinsonRow, ...]
    portfolio_return: float
    benchmark_return: float
    method: str

    @property
    def allocation(self) -> float:
        return math.fsum(r.allocation for r in self.rows)

    @property
    def selection(self) -> float:
        return math.fsum(r.selection for r in self.rows)

    @property
    def interaction(self) -> float:
        return math.fsum(r.interaction for r in self.rows)

    @property
    def active(self) -> float:
        return self.portfolio_return - self.benchmark_return


def brinson_fachler(
    portfolio_weights: Mapping[str, float],
    benchmark_weights: Mapping[str, float],
    portfolio_returns: Mapping[str, float],
    benchmark_returns: Mapping[str, float],
    *,
    method: Literal["fachler", "bhb"] = "fachler",
) -> BrinsonResult:
    """Single-period arithmetic Brinson attribution by segment.

    * allocation  ``(wp_i - wb_i) (Rb_i - Rb)``  (``bhb``: ``(wp_i - wb_i) Rb_i``);
    * selection   ``wb_i (Rp_i - Rb_i)``;
    * interaction ``(wp_i - wb_i)(Rp_i - Rb_i)``.

    ``Rb`` is the total benchmark return.  Both weight dicts must have the same segments and sum
    to 1 (treat cash/leverage as a segment); each segment needs both returns even at zero weight
    (use any placeholder equal to the other side's return to get zero selection).  The three
    effects sum to ``Rp - Rb`` for both methods; the ``fachler`` allocation is zero for a segment
    that performs like the benchmark.
    """
    keys = list(benchmark_weights)
    for label, mp in (
        ("portfolio_weights", portfolio_weights),
        ("portfolio_returns", portfolio_returns),
        ("benchmark_returns", benchmark_returns),
    ):
        if set(mp) != set(keys):
            raise ValueError(f"{label} must have the same segments as benchmark_weights")
    if not keys:
        raise ValueError("at least one segment is required")
    for label, mp in (
        ("portfolio_weights", portfolio_weights),
        ("benchmark_weights", benchmark_weights),
        ("portfolio_returns", portfolio_returns),
        ("benchmark_returns", benchmark_returns),
    ):
        for k, v in mp.items():
            if not math.isfinite(float(v)):
                raise ValueError(f"{label}[{k!r}] must be finite")
    wp_sum = math.fsum(portfolio_weights.values())
    wb_sum = math.fsum(benchmark_weights.values())
    if abs(wp_sum - 1.0) > 1e-8 or abs(wb_sum - 1.0) > 1e-8:
        raise ValueError("portfolio_weights and benchmark_weights must each sum to 1")
    if method not in ("fachler", "bhb"):
        raise ValueError("method must be 'fachler' or 'bhb'")
    rb_total = math.fsum(benchmark_weights[k] * benchmark_returns[k] for k in keys)
    rp_total = math.fsum(portfolio_weights[k] * portfolio_returns[k] for k in keys)
    rows = []
    for k in keys:
        dw = portfolio_weights[k] - benchmark_weights[k]
        dr = portfolio_returns[k] - benchmark_returns[k]
        base = benchmark_returns[k] - (rb_total if method == "fachler" else 0.0)
        rows.append(BrinsonRow(k, dw * base, benchmark_weights[k] * dr, dw * dr))
    return BrinsonResult(tuple(rows), rp_total, rb_total, method)


@dataclass(frozen=True)
class LinkedAttribution:
    """Multi-period attribution reconciled to the compounded active return.

    ``portfolio_return``/``benchmark_return`` are the compounded period returns and
    ``active_return`` their difference; ``allocation + selection + interaction == active_return``
    holds exactly (to rounding) for both methods.
    """

    rows: tuple[BrinsonRow, ...]
    portfolio_return: float
    benchmark_return: float
    method: str

    @property
    def allocation(self) -> float:
        return math.fsum(r.allocation for r in self.rows)

    @property
    def selection(self) -> float:
        return math.fsum(r.selection for r in self.rows)

    @property
    def interaction(self) -> float:
        return math.fsum(r.interaction for r in self.rows)

    @property
    def active_return(self) -> float:
        return self.portfolio_return - self.benchmark_return


def _carino_k(rp: float, rb: float) -> float:
    if abs(rp - rb) < 1e-12:
        return 1.0 / (1.0 + rp)
    return (math.log1p(rp) - math.log1p(rb)) / (rp - rb)


def link_attribution(
    periods: Sequence[BrinsonResult], method: Literal["carino", "menchero"] = "carino"
) -> LinkedAttribution:
    """Link single-period Brinson results so effects add up to ``Rp - Rb`` over the whole span.

    * ``carino`` (Carino 1999): each period's effects are scaled by ``k_t / K`` with
      ``k_t = (ln(1+Rp_t) - ln(1+Rb_t)) / (Rp_t - Rb_t)`` and ``K`` the same ratio for the
      compounded returns (limit ``1/(1+R)`` when equal).
    * ``menchero`` (Menchero 2000): scale by ``M + a_t`` with
      ``M = ((Rp-Rb)/T) / ((1+Rp)^(1/T) - (1+Rb)^(1/T))`` and
      ``a_t = (Rp - Rb - M sum_s A_s) A_t / sum_s A_s^2`` (``A_t = Rp_t - Rb_t``; for ``Rp = Rb``
      the limit ``M = (1+Rp)^((T-1)/T)`` is used).  This is the form in R PortfolioAttribution
      ``Menchero``, except that R sets ``a_t = 0`` when ``Rp = Rb``, which then fails to
      reconcile unless ``sum A_s = 0``; here ``a_t`` is kept so the total always reconciles.

    All periods must cover the same segments in the same order.  Whole-sample linking.
    """
    if not periods:
        raise ValueError("periods must not be empty")
    segs = [r.segment for r in periods[0].rows]
    for p in periods:
        if [r.segment for r in p.rows] != segs:
            raise ValueError("every period must have the same segments in the same order")
    t_n = len(periods)
    rp = 1.0
    rb = 1.0
    for p in periods:
        rp *= 1.0 + p.portfolio_return
        rb *= 1.0 + p.benchmark_return
    rp -= 1.0
    rb -= 1.0
    if method == "carino":
        big_k = _carino_k(rp, rb)
        coef = [_carino_k(p.portfolio_return, p.benchmark_return) / big_k for p in periods]
    elif method == "menchero":
        acts = [p.portfolio_return - p.benchmark_return for p in periods]
        if abs(rp - rb) < 1e-12:
            m = (1.0 + rp) ** ((t_n - 1.0) / t_n)
        else:
            m = ((rp - rb) / t_n) / ((1.0 + rp) ** (1.0 / t_n) - (1.0 + rb) ** (1.0 / t_n))
        denom = math.fsum(a * a for a in acts)
        gap = rp - rb - m * math.fsum(acts)
        coef = [m + (gap * a / denom if denom > 0.0 else 0.0) for a in acts]
    else:
        raise ValueError("method must be 'carino' or 'menchero'")
    rows = []
    for j, seg in enumerate(segs):
        rows.append(
            BrinsonRow(
                seg,
                math.fsum(c * p.rows[j].allocation for c, p in zip(coef, periods, strict=True)),
                math.fsum(c * p.rows[j].selection for c, p in zip(coef, periods, strict=True)),
                math.fsum(c * p.rows[j].interaction for c, p in zip(coef, periods, strict=True)),
            )
        )
    return LinkedAttribution(tuple(rows), rp, rb, method)


# --------------------------------------------------------------------------- linear clone


@dataclass(frozen=True)
class CloneResult:
    """Rolling linear clone (Hasanhodzic-Lo).

    ``clone[t]`` is ``None`` for the first ``window`` dates; otherwise the clone return, built
    from loadings fitted on ``t-window .. t-1`` applied to the factors at ``t``.  ``betas[t]``
    holds the loadings used (and ``alphas[t]`` the fitted intercept, dropped from the clone unless
    ``include_alpha``).
    """

    clone: list[float | None]
    betas: list[dict[str, float] | None]
    alphas: list[float | None]
    window: int


def rolling_clone(
    returns: Sequence[float],
    factors: Mapping[str, Sequence[float]],
    *,
    window: int = 24,
    include_alpha: bool = False,
) -> CloneResult:
    """Rolling OLS replication: loadings from the previous ``window`` periods, applied forward.

    Causal: ``clone[t]`` depends on ``returns[t-window .. t-1]`` and ``factors[t-window .. t]``only
    (never on ``returns[t]`` or later).  The paper's 24-month, five-factor setting is
    ``window=24`` with five factor series.  Clones typically earn less than the fund; the alpha
    is excluded by default so the clone is a pure beta replica.
    """
    r = _series(returns, "returns")
    panel = _panel(factors, len(r))
    names = list(panel)
    if window < len(names) + 3:
        raise ValueError("window must be at least len(factors) + 3")
    clone: list[float | None] = []
    betas: list[dict[str, float] | None] = []
    alphas: list[float | None] = []
    for t in range(len(r)):
        if t < window:
            clone.append(None)
            betas.append(None)
            alphas.append(None)
            continue
        fit = ols_hac(r[t - window : t], {nm: panel[nm][t - window : t] for nm in names}, lags=0)
        b = {nm: fit.coef(nm) for nm in names}
        a = fit.coef("alpha")
        value = math.fsum(b[nm] * panel[nm][t] for nm in names) + (a if include_alpha else 0.0)
        clone.append(value)
        betas.append(b)
        alphas.append(a)
    return CloneResult(clone, betas, alphas, window)


@dataclass(frozen=True)
class CloneDiagnostics:
    """Fund-versus-clone comparison over the dates where a clone exists."""

    n: int
    correlation: float
    mean_fund: float
    mean_clone: float
    vol_fund: float
    vol_clone: float
    tracking_error: float
    r_squared: float


def clone_diagnostics(returns: Sequence[float], result: CloneResult) -> CloneDiagnostics:
    """Correlation, means, volatilities, tracking error and ``1 - Var(fund-clone)/Var(fund)``."""
    r = _series(returns, "returns")
    if len(r) != len(result.clone):
        raise ValueError("returns must match the clone length")
    pairs = [(a, b) for a, b in zip(r, result.clone, strict=True) if b is not None]
    if len(pairs) < 3:
        raise ValueError("need at least 3 dates with a clone")
    a = [p[0] for p in pairs]
    b = [p[1] for p in pairs]
    n = len(a)
    ma, mb = math.fsum(a) / n, math.fsum(b) / n
    va = math.fsum((v - ma) ** 2 for v in a) / (n - 1)
    vb = math.fsum((v - mb) ** 2 for v in b) / (n - 1)
    cov = math.fsum((x - ma) * (y - mb) for x, y in zip(a, b, strict=True)) / (n - 1)
    diff = [x - y for x, y in zip(a, b, strict=True)]
    md = math.fsum(diff) / n
    vd = math.fsum((v - md) ** 2 for v in diff) / (n - 1)
    corr = cov / math.sqrt(va * vb) if va > 0.0 and vb > 0.0 else math.nan
    return CloneDiagnostics(
        n,
        corr,
        ma,
        mb,
        math.sqrt(va),
        math.sqrt(vb),
        math.sqrt(vd),
        1.0 - vd / va if va > 0.0 else math.nan,
    )
