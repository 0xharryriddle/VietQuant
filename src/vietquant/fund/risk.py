"""Fund risk: position book, exposures, VaR/ES, factor risk, stress, liquidity and limits.

Conventions
-----------
* A :class:`Position` is one line of the book.  Give either ``quantity`` (shares, contracts,
  base units) or ``weight`` (signed fraction of NAV).  Signed market value in the *base currency*
  is ``quantity * price * multiplier * fx_rate`` (``fx_rate`` = base units per local unit), or
  ``weight * nav``.  Shorts are negative.  A :class:`PositionBook` holds unique symbols and the
  NAV in base currency; exposures are reported both in base currency and as fractions of NAV.
* Return panels are ``dict[str, list[float | None]]`` of simple per-period returns on a shared
  timestamp axis (``None`` = no observation).  Estimation drops, listwise, every period in
  which any needed symbol is missing.  VaR and ES are *positive losses* as a fraction of NAV
  (and in currency); multi-period horizons scale by ``sqrt(h)`` (i.i.d. assumption).
* VaR/ES reuse :mod:`vietquant.portfolio.risk` (``historical_var``, ``historical_cvar``,
  ``parametric_var``, ``parametric_cvar``, ``component_risk``, ``FactorModel``); the historical
  pair is the library-wide definition of :func:`vietquant.analytics.value_at_risk` (the
  ``ceil(level T)``-th smallest loss) and
  :func:`vietquant.analytics.conditional_value_at_risk` (Rockafellar-Uryasev), so ``fund``,
  ``portfolio`` and ``risk.backtest`` count the same violations.  The EWMA covariance is
  :func:`vietquant.portfolio.covariance.ewma_covariance`.  Methods: ``historical`` (sample as
  given), ``parametric`` (zero-mean normal, sample covariance), ``ewma`` (zero-mean normal,
  RiskMetrics EWMA covariance, JP Morgan/Reuters 1996) and ``fhs`` (filtered historical
  simulation: portfolio returns standardised by an EWMA volatility and rescaled to the current
  volatility, Barone-Adesi, Giannopoulos and Vosper 1999).  All use data through the last row
  only; :func:`var_series` gives the causal rolling version.
* Euler allocation: for the normal methods ``component_i = w_i dVaR/dw_i`` sums to VaR; the
  historical component ES is ``-sum_t c_t w_i r_ti / ((1-level) T)`` with Rockafellar-Uryasev
  scenario weights ``c_t`` (1 for the worst ``T-k`` days, a fractional weight on the boundary
  day, ``k = ceil(level T)``) and always sums exactly to ``historical_cvar``.
* Stress tests are in factor space through :class:`vietquant.portfolio.risk.FactorModel`:
  ``pnl = x'shock`` with ``x = B'w``; specific returns and alphas are set to 0.  The named
  presets use factors ``equity`` (S&P 500 price return), ``rates_10y`` (absolute change of the
  10-year Treasury constant-maturity yield in decimal, +0.01 = +100bp), ``vix`` (change in VIX
  points) and ``stat_arb_contrarian`` (return of an unleveraged equity contrarian strategy).  The
  model's own factor names are mapped to preset names with ``factor_map``; presets do not
  apply to a book unless the model has factors for them (see the pitfall in the docs).
* Liquidity: days to liquidate ``|q| / (participation ADV)``; ``pct liquidated by day d`` is
  value weighted ``sum_i |MV_i| min(1, d / DTL_i) / gross``; the one-shot impact cost uses the
  square-root law ``Y sigma_D sqrt(|q| / ADV)`` (:func:`vietquant.optimal.impact.sqrt_impact`)
  on the whole order.  ``ADV`` is in the units of ``quantity`` (shares/contracts) and
  ``daily_vol`` is a fraction.
* Limits: :class:`Limit` + :func:`evaluate_limits` -> :class:`BreachReport`.  A decision at ``t``
  uses only the book, VaR, betas, liquidity profile and NAV history passed in (all as of ``t``).

Stress-scenario sources (index levels and yields verified 2026-11-30 against the cited page;
see each preset's ``verification``): FRED ``SP500``, ``DGS10`` and ``VIXCLS`` (St. Louis Fed;
S&P Dow Jones Indices, Federal Reserve H.15, Cboe), Reuters "Key dates and milestones in the
S&P 500's history", Cboe "After the Volpocalypse" (2018), Khandani and Lo, "What happened to
the quants in August 2007?" (working-paper draft, 2007; *J. Financial Markets* 14(1), 1-46,
2011).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date

from vietquant.optimal.impact import sqrt_impact
from vietquant.portfolio.covariance import ewma_covariance, sample_covariance
from vietquant.portfolio.risk import (
    FactorModel,
    component_risk,
    historical_cvar,
    historical_var,
    marginal_risk,
    parametric_cvar,
    parametric_var,
    portfolio_returns,
    portfolio_volatility,
)

__all__ = [
    "SCENARIOS",
    "BreachReport",
    "Bucket",
    "ExposureReport",
    "FactorRisk",
    "Limit",
    "LimitResult",
    "LiquidityLine",
    "LiquidityProfile",
    "Position",
    "PositionBook",
    "RiskContributions",
    "RiskMeasure",
    "StressReport",
    "StressScenario",
    "apply_asset_shocks",
    "evaluate_limits",
    "exposure_report",
    "factor_risk",
    "liquidity_profile",
    "risk_contributions",
    "stress_test",
    "value_at_risk",
    "var_series",
    "weights",
]


def _fin(name: str, v: object) -> float:
    if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v):
        raise ValueError(f"{name} must be a finite number")
    return float(v)


# ----------------------------------------------------------------------------------------
# Position book
# ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Position:
    """One book line (see module docstring for the value convention).

    ``adv`` is average daily volume in units of ``quantity``; ``daily_vol`` the daily return
    volatility (fraction); ``beta`` the beta to the book's benchmark; ``country`` and ``sector``
    are free labels used for grouping.
    """

    symbol: str
    price: float
    quantity: float | None = None
    weight: float | None = None
    multiplier: float = 1.0
    asset_class: str = "equity"
    currency: str = "USD"
    sector: str = "unclassified"
    country: str = "unclassified"
    beta: float = 1.0
    adv: float | None = None
    daily_vol: float | None = None
    fx_rate: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.symbol, str) or not self.symbol:
            raise ValueError("symbol must be a non-empty string")
        if (self.quantity is None) == (self.weight is None):
            raise ValueError(f"{self.symbol}: give exactly one of quantity or weight")
        if _fin("price", self.price) <= 0:
            raise ValueError(f"{self.symbol}: price must be positive")
        if _fin("multiplier", self.multiplier) <= 0:
            raise ValueError(f"{self.symbol}: multiplier must be positive")
        if _fin("fx_rate", self.fx_rate) <= 0:
            raise ValueError(f"{self.symbol}: fx_rate must be positive")
        _fin("beta", self.beta)
        if self.quantity is not None:
            _fin("quantity", self.quantity)
        if self.weight is not None:
            _fin("weight", self.weight)
        if self.adv is not None and _fin("adv", self.adv) <= 0:
            raise ValueError(f"{self.symbol}: adv must be positive")
        if self.daily_vol is not None and _fin("daily_vol", self.daily_vol) < 0:
            raise ValueError(f"{self.symbol}: daily_vol must be non-negative")

    def market_value(self, nav: float) -> float:
        """Signed base-currency market value."""
        if self.weight is not None:
            return self.weight * nav
        assert self.quantity is not None
        return self.quantity * self.price * self.multiplier * self.fx_rate

    def units(self, nav: float) -> float:
        """Signed quantity (shares/contracts), derived from ``weight`` if needed."""
        if self.quantity is not None:
            return self.quantity
        return self.market_value(nav) / (self.price * self.multiplier * self.fx_rate)


@dataclass(frozen=True)
class PositionBook:
    """Unique-symbol positions and the base-currency NAV they are measured against."""

    positions: tuple[Position, ...]
    nav: float

    def __post_init__(self) -> None:
        if _fin("nav", self.nav) <= 0:
            raise ValueError("nav must be positive")
        object.__setattr__(self, "positions", tuple(self.positions))
        symbols = [p.symbol for p in self.positions]
        if len(set(symbols)) != len(symbols):
            raise ValueError("positions must have unique symbols; aggregate duplicates first")

    @property
    def symbols(self) -> tuple[str, ...]:
        return tuple(p.symbol for p in self.positions)

    def market_values(self) -> dict[str, float]:
        return {p.symbol: p.market_value(self.nav) for p in self.positions}


def weights(book: PositionBook) -> dict[str, float]:
    """Signed market value over NAV per symbol."""
    return {s: v / book.nav for s, v in book.market_values().items()}


# ----------------------------------------------------------------------------------------
# Exposures
# ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Bucket:
    """Long and short (positive magnitude) base-currency exposure of one group."""

    long: float
    short: float

    @property
    def gross(self) -> float:
        return self.long + self.short

    @property
    def net(self) -> float:
        return self.long - self.short


@dataclass(frozen=True)
class ExposureReport:
    """Book exposures in base currency; ``leverage = gross / nav``, ``net_leverage = net / nav``.

    ``beta_adjusted_net = sum(beta_i MV_i) / nav`` (net market beta in multiples of NAV).
    """

    nav: float
    long: float
    short: float
    gross: float
    net: float
    leverage: float
    net_leverage: float
    beta_adjusted_net: float
    by_asset_class: Mapping[str, Bucket]
    by_sector: Mapping[str, Bucket]
    by_currency: Mapping[str, Bucket]
    by_country: Mapping[str, Bucket]


def _bucketise(book: PositionBook, mv: Mapping[str, float], key: str) -> dict[str, Bucket]:
    longs: dict[str, float] = {}
    shorts: dict[str, float] = {}
    for p in book.positions:
        k = getattr(p, key)
        v = mv[p.symbol]
        longs.setdefault(k, 0.0)
        shorts.setdefault(k, 0.0)
        if v >= 0:
            longs[k] += v
        else:
            shorts[k] += -v
    return {k: Bucket(longs[k], shorts[k]) for k in sorted(longs)}


def exposure_report(book: PositionBook) -> ExposureReport:
    """Long/short/gross/net, leverage, beta-adjusted net and the four group breakdowns."""
    mv = book.market_values()
    long = math.fsum(v for v in mv.values() if v > 0)
    short = math.fsum(-v for v in mv.values() if v < 0)
    beta = math.fsum(p.beta * mv[p.symbol] for p in book.positions)
    return ExposureReport(
        book.nav,
        long,
        short,
        long + short,
        long - short,
        (long + short) / book.nav,
        (long - short) / book.nav,
        beta / book.nav,
        _bucketise(book, mv, "asset_class"),
        _bucketise(book, mv, "sector"),
        _bucketise(book, mv, "currency"),
        _bucketise(book, mv, "country"),
    )


# ----------------------------------------------------------------------------------------
# VaR / ES
# ----------------------------------------------------------------------------------------

_METHODS = ("historical", "parametric", "ewma", "fhs")


@dataclass(frozen=True)
class RiskMeasure:
    """Positive-loss VaR and ES over ``horizon`` periods, as fraction of NAV and in currency."""

    method: str
    level: float
    horizon: float
    var: float
    es: float
    nav: float
    n_obs: int

    @property
    def var_amount(self) -> float:
        return self.var * self.nav

    @property
    def es_amount(self) -> float:
        return self.es * self.nav


def _panel_rows(
    panel: Mapping[str, Sequence[float | None]], symbols: Sequence[str]
) -> list[list[float]]:
    missing = [s for s in symbols if s not in panel]
    if missing:
        raise ValueError(f"panel has no returns for: {', '.join(missing)}")
    n = {len(panel[s]) for s in symbols}
    if len(n) != 1:
        raise ValueError("panel series must share one length")
    rows: list[list[float]] = []
    for t in range(n.pop()):
        row = [panel[s][t] for s in symbols]
        if any(v is None for v in row):
            continue
        out = [_fin(f"panel[{s!r}]", v) for s, v in zip(symbols, row, strict=True)]
        rows.append(out)
    return rows


def _check_level(level: float, horizon: float) -> None:
    if not (isinstance(level, int | float) and 0.5 <= level < 1.0):
        raise ValueError("level must satisfy 0.5 <= level < 1")
    if not (math.isfinite(horizon) and horizon > 0):
        raise ValueError("horizon must be positive and finite")


def _check_lambda(lam: float) -> None:
    if not (isinstance(lam, int | float) and 0.0 < lam < 1.0):
        raise ValueError("ewma_lambda must satisfy 0 < lambda < 1")


def _fhs(p: Sequence[float], level: float, lam: float, burn_in: int) -> tuple[float, float]:
    """Filtered historical simulation on a portfolio return series: (VaR, ES) one period ahead."""
    t = len(p)
    if burn_in < 2 or t - burn_in < 10:
        raise ValueError("fhs needs at least burn_in + 10 observations and burn_in >= 2")
    s2 = math.fsum(v * v for v in p[:burn_in]) / burn_in
    z: list[float] = []
    for i in range(t):
        if i > 0:
            s2 = lam * s2 + (1.0 - lam) * p[i - 1] ** 2
        if i >= burn_in:
            if s2 <= 0.0:
                raise ValueError("zero filtered volatility")
            z.append(p[i] / math.sqrt(s2))
    s2_next = lam * s2 + (1.0 - lam) * p[-1] ** 2
    sigma = math.sqrt(s2_next)
    return sigma * historical_var(z, level), sigma * historical_cvar(z, level)


def _measure(
    w: Sequence[float],
    rows: list[list[float]],
    method: str,
    level: float,
    horizon: float,
    lam: float,
    burn_in: int,
) -> tuple[float, float]:
    """One-period (VaR, ES) as positive fractions of NAV."""
    if method == "historical":
        p = portfolio_returns(w, rows)
        return historical_var(p, level), historical_cvar(p, level)
    if method in ("parametric", "ewma"):
        cov = sample_covariance(rows) if method == "parametric" else ewma_covariance(rows, lam)
        return parametric_var(w, cov, level=level), parametric_cvar(w, cov, level=level)
    p = portfolio_returns(w, rows)
    return _fhs(p, level, lam, burn_in)


def value_at_risk(
    book: PositionBook,
    panel: Mapping[str, Sequence[float | None]],
    *,
    method: str = "historical",
    level: float = 0.99,
    horizon: float = 1.0,
    ewma_lambda: float = 0.94,
    burn_in: int = 20,
) -> RiskMeasure:
    """VaR and ES of the current book (weights held constant) from a return panel.

    ``method`` in ``historical | parametric | ewma | fhs`` (see module docstring); ``horizon``
    in panel periods, scaled by ``sqrt(h)``.  Mean returns are not removed for ``historical``
    and ``fhs`` (portfolio returns taken as given) and are zero for the normal methods.
    ``burn_in`` is the EWMA seed window for ``fhs``.  Whole-sample estimator: pass only data
    through the decision date.  Symbols in the book must all be in the panel.
    """
    if method not in _METHODS:
        raise ValueError(f"method must be one of {', '.join(_METHODS)}")
    _check_level(level, horizon)
    _check_lambda(ewma_lambda)
    w_map = weights(book)
    symbols = list(book.symbols)
    rows = _panel_rows(panel, symbols)
    if len(rows) < 3:
        raise ValueError("need at least 3 complete observations")
    var, es = _measure(
        [w_map[s] for s in symbols], rows, method, level, horizon, ewma_lambda, burn_in
    )
    scale = math.sqrt(horizon)
    return RiskMeasure(method, level, horizon, var * scale, es * scale, book.nav, len(rows))


def var_series(
    book_weights: Mapping[str, float],
    panel: Mapping[str, Sequence[float | None]],
    *,
    window: int,
    method: str = "historical",
    level: float = 0.99,
    ewma_lambda: float = 0.94,
    burn_in: int = 20,
) -> list[float | None]:
    """Causal rolling one-period VaR of fixed weights: element ``t`` uses periods ``t-window+1..t``.

    ``None`` where fewer than ``window`` panel rows exist or the window has fewer than 10 complete
    rows (missing data) or the estimator cannot run.  Changing the panel after ``t`` never
    changes element ``t``.
    """
    if method not in _METHODS:
        raise ValueError(f"method must be one of {', '.join(_METHODS)}")
    if not isinstance(window, int) or window < 10:
        raise ValueError("window must be an integer >= 10")
    _check_level(level, 1.0)
    _check_lambda(ewma_lambda)
    symbols = list(book_weights)
    w = [_fin("book_weights", book_weights[s]) for s in symbols]
    missing = [s for s in symbols if s not in panel]
    if missing:
        raise ValueError(f"panel has no returns for: {', '.join(missing)}")
    t_len = {len(panel[s]) for s in symbols}
    if len(t_len) != 1:
        raise ValueError("panel series must share one length")
    total = t_len.pop()
    out: list[float | None] = []
    for t in range(total):
        if t + 1 < window:
            out.append(None)
            continue
        sub = {s: panel[s][t + 1 - window : t + 1] for s in symbols}
        rows = _panel_rows(sub, symbols)
        if len(rows) < 10:
            out.append(None)
            continue
        try:
            out.append(_measure(w, rows, method, level, 1.0, ewma_lambda, burn_in)[0])
        except ValueError:
            out.append(None)
    return out


# ----------------------------------------------------------------------------------------
# Contributions
# ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RiskContributions:
    """Euler decomposition (fractions of NAV, positive = adds risk).

    ``marginal_vol_i = d sigma / d w_i``; ``component_vol_i = w_i marginal_vol_i`` (sums to
    ``sigma``); ``pct_i = component_vol_i / sigma``.  ``component_var`` sums to ``var`` for the
    normal methods (``None`` for ``historical``); ``component_es`` sums to ``es`` (historical:
    tail mean, see module docstring).  ``marginal_var_i = d VaR / d w_i`` for normal methods.
    """

    method: str
    level: float
    sigma: float
    var: float
    es: float
    weights: Mapping[str, float]
    marginal_vol: Mapping[str, float]
    component_vol: Mapping[str, float]
    pct: Mapping[str, float]
    marginal_var: Mapping[str, float] | None
    component_var: Mapping[str, float] | None
    component_es: Mapping[str, float]


def risk_contributions(
    book: PositionBook,
    panel: Mapping[str, Sequence[float | None]],
    *,
    method: str = "parametric",
    level: float = 0.99,
    ewma_lambda: float = 0.94,
) -> RiskContributions:
    """Marginal and component risk per position; ``method`` in ``historical | parametric | ewma``.

    ``historical`` uses the sample covariance for the volatility split and the tail-day average
    for component ES.  One-period horizon.
    """
    if method not in ("historical", "parametric", "ewma"):
        raise ValueError("method must be one of historical, parametric, ewma")
    _check_level(level, 1.0)
    _check_lambda(ewma_lambda)
    w_map = weights(book)
    symbols = list(book.symbols)
    rows = _panel_rows(panel, symbols)
    if len(rows) < 3:
        raise ValueError("need at least 3 complete observations")
    w = [w_map[s] for s in symbols]
    cov = ewma_covariance(rows, ewma_lambda) if method == "ewma" else sample_covariance(rows)
    sigma = portfolio_volatility(w, cov)
    if sigma == 0.0:
        raise ValueError("portfolio has zero risk: contributions are undefined")
    marg = marginal_risk(w, cov)
    comp = component_risk(w, cov)
    pct = [c / sigma for c in comp]
    names = symbols

    def as_map(xs: Sequence[float]) -> dict[str, float]:
        return dict(zip(names, xs, strict=True))

    if method == "historical":
        p = portfolio_returns(w, rows)
        t = len(p)
        # Rockafellar-Uryasev weights, as in historical_cvar: the worst t-k scenarios count
        # fully, the k-th worst counts (1-level)*t-(t-k) (zero when (1-level)*t is an integer).
        m = (1.0 - level) * t
        k = max(1, math.ceil(level * t - 1e-12))
        order = sorted(range(t), key=lambda i: p[i])
        wt = {i: 1.0 for i in order[: t - k]}
        wt[order[t - k]] = max(0.0, m - (t - k))
        ces = [-math.fsum(c * w[j] * rows[i][j] for i, c in wt.items()) / m for j in range(len(w))]
        return RiskContributions(
            method,
            level,
            sigma,
            historical_var(p, level),
            historical_cvar(p, level),
            as_map(w),
            as_map(marg),
            as_map(comp),
            as_map(pct),
            None,
            None,
            as_map(ces),
        )
    var = parametric_var(w, cov, level=level)
    es = parametric_cvar(w, cov, level=level)
    z = var / sigma
    return RiskContributions(
        method,
        level,
        sigma,
        var,
        es,
        as_map(w),
        as_map(marg),
        as_map(comp),
        as_map(pct),
        as_map([z * m for m in marg]),
        as_map([var * q for q in pct]),
        as_map([es * q for q in pct]),
    )


# ----------------------------------------------------------------------------------------
# Factor decomposition and stress
# ----------------------------------------------------------------------------------------


def _model_weights(book: PositionBook, model: FactorModel) -> list[float]:
    w_map = weights(book)
    unknown = sorted(set(w_map) - set(model.assets))
    if unknown:
        raise ValueError(f"factor model has no asset for: {', '.join(unknown)}")
    return [w_map.get(a, 0.0) for a in model.assets]


@dataclass(frozen=True)
class FactorRisk:
    """Per-period factor/specific split of the book's volatility (fractions of NAV).

    ``exposures`` are portfolio factor betas ``B'w`` (return per unit factor move);
    ``factor_variance_contribution`` sums to the factor variance; shares sum to 1.
    """

    total_vol: float
    factor_vol: float
    specific_vol: float
    factor_share: float
    exposures: Mapping[str, float]
    factor_variance_contribution: Mapping[str, float]
    specific_variance_contribution: Mapping[str, float]


def factor_risk(book: PositionBook, model: FactorModel) -> FactorRisk:
    """Decompose the book's variance through ``model.decompose`` (assets missing from the book
    count as zero weight; book symbols absent from the model raise)."""
    d = model.decompose(_model_weights(book, model))
    return FactorRisk(
        math.sqrt(d.total_variance),
        math.sqrt(d.factor_variance),
        math.sqrt(d.specific_variance),
        d.factor_share,
        dict(d.exposures),
        dict(d.factor_contributions),
        dict(d.specific_contributions),
    )


@dataclass(frozen=True)
class StressScenario:
    """Named factor-space scenario.

    ``shocks`` are in the units of the module docstring; ``anchors`` the (start, end) source
    levels they were computed from; ``sources``/``verification`` map each factor to the URL(s) and
    the grade of verification (who published the numbers and when they were checked);
    ``notes`` lists caveats and anything not verified.
    """

    name: str
    description: str
    start: date
    end: date
    shocks: Mapping[str, float]
    anchors: Mapping[str, tuple[float, float]]
    sources: Mapping[str, tuple[str, ...]]
    verification: Mapping[str, str]
    notes: str = ""


_FRED = "https://fred.stlouisfed.org/series/"
_REUTERS_PEAK = (
    "https://www.reuters.com/article/business/"
    "key-dates-and-milestones-in-the-s-p-500s-history-idUSBRE9450WL"
)
_REUTERS_TROUGH = (
    "https://www.reuters.com/article/business/"
    "key-dates-and-milestones-in-the-s-p-500s-history-idUSDEE9390I0"
)
_CBOE = (
    "https://cdn.cboe.com/resources/education/research_publications/"
    "after-the-volpocalypse-market-observation.pdf"
)
_KL = "https://www.mit.edu/~alo/Papers/august07.pdf"
_V_FRED = "FRED series checked 2026-11-30 (graph CSV for the two dates)"


def _scenario(
    name: str,
    description: str,
    start: date,
    end: date,
    equity: tuple[float, float] | None,
    rates: tuple[float, float] | None,
    vix: tuple[float, float] | None,
    *,
    equity_src: tuple[str, ...],
    equity_ver: str,
    notes: str = "",
) -> StressScenario:
    shocks: dict[str, float] = {}
    anchors: dict[str, tuple[float, float]] = {}
    sources: dict[str, tuple[str, ...]] = {}
    ver: dict[str, str] = {}
    if equity is not None:
        shocks["equity"] = equity[1] / equity[0] - 1.0
        anchors["equity"] = equity
        sources["equity"] = equity_src
        ver["equity"] = equity_ver
    if rates is not None:
        shocks["rates_10y"] = (rates[1] - rates[0]) / 100.0
        anchors["rates_10y"] = rates
        sources["rates_10y"] = (_FRED + "DGS10",)
        ver["rates_10y"] = _V_FRED + " DGS10 (Board of Governors H.15), percent"
    if vix is not None:
        shocks["vix"] = vix[1] - vix[0]
        anchors["vix"] = vix
        sources["vix"] = (_FRED + "VIXCLS",)
        ver["vix"] = _V_FRED + " VIXCLS (Cboe), index points"
    return StressScenario(name, description, start, end, shocks, anchors, sources, ver, notes)


_FRED_SPX = "FRED SP500 (S&P Dow Jones Indices) checked 2026-11-30 for both dates"

SCENARIOS: dict[str, StressScenario] = {
    "gfc": _scenario(
        "gfc",
        "Global financial crisis: S&P 500 closing peak to closing trough",
        date(2007, 10, 9),
        date(2009, 3, 9),
        (1565.15, 676.53),
        (4.67, 2.89),
        (16.12, 49.68),
        equity_src=(_REUTERS_PEAK, _REUTERS_TROUGH),
        equity_ver=(
            "Reuters timeline (secondary press; S&P index file and FRED SP500, which starts "
            "2016-11, not available for these dates) checked 2026-11-30"
        ),
        notes="Equity levels are press-sourced; yield and VIX from FRED.",
    ),
    "quant_quake_2007": StressScenario(
        "quant_quake_2007",
        "August 2007 quant quake: Lo-MacKinlay contrarian strategy, 7-9 Aug 2007",
        date(2007, 8, 6),
        date(2007, 8, 9),
        {"stat_arb_contrarian": -0.0685, "vix": 26.48 - 22.94},
        {"vix": (22.94, 26.48)},
        {
            "stat_arb_contrarian": (_KL,),
            "vix": (_FRED + "VIXCLS",),
        },
        {
            "stat_arb_contrarian": (
                "Khandani-Lo working paper draft (2007): unleveraged daily returns -1.16%, "
                "-2.83%, -2.86% on Aug 7, 8, 9 = -6.85% cumulative; read in the paper text "
                "2026-11-30; the 2011 journal version was not checked"
            ),
            "vix": _V_FRED + " VIXCLS, index points (2007-08-06 close to 2007-08-09 close)",
        },
        notes=(
            "No equity index level is pinned: the event was market-neutral and the S&P 500 "
            "level was not verified against an official source. Apply the contrarian factor to "
            "a book with a stat-arb factor; leverage of 8:1 (paper) would multiply it by 8."
        ),
    ),
    "volmageddon_2018": _scenario(
        "volmageddon_2018",
        "Volmageddon: 2018-02-05 (S&P 500 -4.10%, VIX 17.31 to 37.32)",
        date(2018, 2, 2),
        date(2018, 2, 5),
        (2762.13, 2648.94),
        (2.84, 2.77),
        (17.31, 37.32),
        equity_src=(_FRED + "SP500",),
        equity_ver=_FRED_SPX + "; Reuters reports -4.10% and a 113.19-point fall",
        notes="VIX close-to-close move also confirmed by the Cboe 'After the Volpocalypse' note.",
    ),
    "covid_2020": _scenario(
        "covid_2020",
        "COVID crash: S&P 500 record close 2020-02-19 to closing low 2020-03-23",
        date(2020, 2, 19),
        date(2020, 3, 23),
        (3386.15, 2237.40),
        (1.56, 0.76),
        (14.38, 61.59),
        equity_src=(_FRED + "SP500",),
        equity_ver=_FRED_SPX,
    ),
    "rates_2022": _scenario(
        "rates_2022",
        "2022 rates shock: calendar-year 2022 (2021-12-31 to 2022-12-30)",
        date(2021, 12, 31),
        date(2022, 12, 30),
        (4766.18, 3839.50),
        (1.52, 3.88),
        (17.22, 21.67),
        equity_src=(_FRED + "SP500",),
        equity_ver=_FRED_SPX,
        notes=(
            "Credit-spread, aggregate-bond and Fed-funds moves are not included: they were not "
            "verified against an official source. Price return, no dividends."
        ),
    ),
}


@dataclass(frozen=True)
class StressReport:
    """Scenario P&L: ``pnl`` as a fraction of NAV, ``pnl_amount`` in base currency.

    ``applied`` are the factor moves actually fed to the model (after ``factor_map`` and, if
    requested, the Gaussian conditional co-movement); ``unmapped`` are scenario factors with no
    model factor (ignored, reported so they are not silently dropped).
    """

    scenario: str
    pnl: float
    pnl_amount: float
    asset_returns: Mapping[str, float]
    applied: Mapping[str, float]
    unmapped: tuple[str, ...]


def stress_test(
    book: PositionBook,
    model: FactorModel,
    scenario: StressScenario | str,
    *,
    factor_map: Mapping[str, str] | None = None,
    conditional: bool = False,
) -> StressReport:
    """Factor-space stress of ``book`` under ``scenario`` (preset name or object).

    ``factor_map`` maps model factor name -> scenario factor name (default: identical names).
    Mapped factors take the scenario shock; others move 0 (or their conditional mean when
    ``conditional=True``, see :meth:`FactorModel.stress`).  Raises ``ValueError`` if no model
    factor is mapped to a scenario factor.
    """
    if isinstance(scenario, str):
        if scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario {scenario!r}")
        sc = SCENARIOS[scenario]
    else:
        sc = scenario
    fmap = dict(factor_map) if factor_map is not None else {f: f for f in model.factors}
    shocks = {f: sc.shocks[s] for f, s in fmap.items() if f in model.factors and s in sc.shocks}
    if not shocks:
        raise ValueError(
            f"no model factor maps to scenario {sc.name!r} factors {sorted(sc.shocks)}; "
            "pass factor_map"
        )
    used = {fmap[f] for f in shocks}
    unmapped = tuple(sorted(set(sc.shocks) - used))
    res = model.stress(_model_weights(book, model), shocks, conditional=conditional)
    return StressReport(
        sc.name,
        res.portfolio_return,
        res.portfolio_return * book.nav,
        dict(res.asset_returns),
        dict(res.factor_moves),
        unmapped,
    )


def apply_asset_shocks(book: PositionBook, shocks: Mapping[str, float]) -> StressReport:
    """Direct asset-level stress: ``pnl = sum w_i shock_i`` (symbols not listed move 0)."""
    unknown = sorted(set(shocks) - set(book.symbols))
    if unknown:
        raise ValueError(f"unknown symbols in shocks: {', '.join(unknown)}")
    w = weights(book)
    shock = {s: _fin(f"shocks[{s!r}]", shocks.get(s, 0.0)) for s in book.symbols}
    pnl = math.fsum(w[s] * shock[s] for s in book.symbols)
    return StressReport("asset_shocks", pnl, pnl * book.nav, shock, {}, ())


# ----------------------------------------------------------------------------------------
# Liquidity
# ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class LiquidityLine:
    """Per-position liquidation figures (``cost`` in base currency, ``impact`` a fraction)."""

    symbol: str
    market_value: float
    days_to_liquidate: float
    impact: float
    cost: float


@dataclass(frozen=True)
class LiquidityProfile:
    """Book liquidity: ``cumulative[d-1]`` is the share of gross value liquidated within ``d``
    days (``d = 1..len``); ``total_cost`` is the sum of one-shot square-root impact costs."""

    participation: float
    lines: tuple[LiquidityLine, ...]
    cumulative: tuple[float, ...]
    max_days: float
    total_cost: float
    cost_fraction_of_nav: float

    def fraction_liquidated(self, days: float) -> float:
        """Share of gross value liquidated within ``days`` (fractional days allowed)."""
        d = _fin("days", days)
        if d < 0:
            raise ValueError("days must be non-negative")
        gross = math.fsum(abs(ln.market_value) for ln in self.lines)
        if gross == 0.0:
            return 1.0
        done = math.fsum(
            abs(ln.market_value) * min(1.0, d / ln.days_to_liquidate) for ln in self.lines
        )
        return done / gross


def liquidity_profile(
    book: PositionBook,
    *,
    participation: float = 0.2,
    impact_y: float = 1.0,
    horizon_days: int | None = None,
) -> LiquidityProfile:
    """Days-to-liquidate, % liquidated by day and square-root impact cost.

    Every non-zero position needs ``adv`` and ``daily_vol`` (``ValueError`` names the symbol).
    ``participation`` in ``(0, 1]`` is the share of ADV traded per day; ``impact_y`` the Y of
    ``Y sigma sqrt(Q/V)``.  ``horizon_days`` defaults to ``ceil(max DTL)`` (at least 1).
    Impact is the whole-order price move applied to the full position value (conservative: the
    average execution price moves about two thirds of this).  Square-root impact is unreliable at
    very small or very large participation; keep ``participation`` modest.
    """
    part = _fin("participation", participation)
    if not 0.0 < part <= 1.0:
        raise ValueError("participation must be in (0, 1]")
    y = _fin("impact_y", impact_y)
    if y < 0:
        raise ValueError("impact_y must be non-negative")
    lines: list[LiquidityLine] = []
    for p in book.positions:
        mv = p.market_value(book.nav)
        if mv == 0.0:
            continue
        if p.adv is None:
            raise ValueError(f"{p.symbol}: adv is required for the liquidity profile")
        if p.daily_vol is None:
            raise ValueError(f"{p.symbol}: daily_vol is required for the liquidity profile")
        q = abs(p.units(book.nav))
        dtl = q / (part * p.adv)
        impact = sqrt_impact(q, p.adv, p.daily_vol, y)
        lines.append(LiquidityLine(p.symbol, mv, dtl, impact, impact * abs(mv)))
    max_days = max((ln.days_to_liquidate for ln in lines), default=0.0)
    n_days = horizon_days if horizon_days is not None else max(1, math.ceil(max_days - 1e-12))
    if not isinstance(n_days, int) or n_days < 1:
        raise ValueError("horizon_days must be a positive integer")
    prof = LiquidityProfile(part, tuple(lines), (), max_days, 0.0, 0.0)
    cum = tuple(prof.fraction_liquidated(d) for d in range(1, n_days + 1))
    total = math.fsum(ln.cost for ln in lines)
    return LiquidityProfile(part, tuple(lines), cum, max_days, total, total / book.nav)


# ----------------------------------------------------------------------------------------
# Limits
# ----------------------------------------------------------------------------------------

_LIMIT_KINDS = (
    "gross",
    "net",
    "single_name",
    "sector",
    "factor_beta",
    "var",
    "liquidity",
    "drawdown",
)


@dataclass(frozen=True)
class Limit:
    """A risk limit.

    ``kind`` and the metric tested (all fractions of NAV unless stated):

    * ``gross``: ``gross / nav``; ``net``: ``|net| / nav``.
    * ``single_name``: largest ``|MV| / nav`` (``scope`` = symbol to test one name).
    * ``sector``: ``|net sector| / nav`` (``basis="gross"`` for gross), worst sector or ``scope``.
    * ``factor_beta``: ``|beta|`` of the factor ``scope`` (required) from ``factor_betas``.
    * ``var``: ``RiskMeasure.var`` (positive loss, fraction of NAV).
    * ``liquidity``: share of gross value liquidated within ``horizon_days``; use
      ``direction="min"`` (e.g. at least 80% within 5 days).
    * ``drawdown``: current drawdown ``1 - NAV_t / max NAV_s (s <= t)`` from ``nav_history``.

    ``direction="max"`` breaches when value ``>`` ``bound``; ``"min"`` when value ``<``.  A
    ``max`` limit is in ``warning`` above ``warn_fraction * bound``; a ``min`` limit below
    ``bound / warn_fraction``.
    """

    name: str
    kind: str
    bound: float
    scope: str | None = None
    direction: str = "max"
    basis: str = "net"
    horizon_days: float | None = None
    warn_fraction: float = 0.9

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("name must be non-empty")
        if self.kind not in _LIMIT_KINDS:
            raise ValueError(f"kind must be one of {', '.join(_LIMIT_KINDS)}")
        if _fin("bound", self.bound) < 0:
            raise ValueError("bound must be non-negative")
        if self.direction not in ("max", "min"):
            raise ValueError("direction must be 'max' or 'min'")
        if self.basis not in ("net", "gross"):
            raise ValueError("basis must be 'net' or 'gross'")
        if not 0.0 < _fin("warn_fraction", self.warn_fraction) <= 1.0:
            raise ValueError("warn_fraction must be in (0, 1]")
        if self.kind == "factor_beta" and not self.scope:
            raise ValueError("factor_beta limits need a scope (factor name)")
        if self.kind == "liquidity" and (self.horizon_days is None or self.horizon_days <= 0):
            raise ValueError("liquidity limits need horizon_days > 0")


@dataclass(frozen=True)
class LimitResult:
    """Outcome of one limit; ``subject`` is the worst symbol/sector/factor, if any."""

    name: str
    kind: str
    subject: str | None
    value: float
    bound: float
    utilisation: float
    status: str  # "ok" | "warning" | "breach"


@dataclass(frozen=True)
class BreachReport:
    """All limit results; helpers select by status."""

    results: tuple[LimitResult, ...] = field(default_factory=tuple)

    @property
    def breaches(self) -> tuple[LimitResult, ...]:
        return tuple(r for r in self.results if r.status == "breach")

    @property
    def warnings(self) -> tuple[LimitResult, ...]:
        return tuple(r for r in self.results if r.status == "warning")

    @property
    def ok(self) -> bool:
        return not self.breaches


def _worst(items: Mapping[str, float], scope: str | None, what: str) -> tuple[str, float]:
    if scope is not None:
        if scope not in items:
            raise ValueError(f"{what} {scope!r} is not in the book")
        return scope, items[scope]
    if not items:
        raise ValueError(f"book has no {what}")
    k = max(items, key=lambda s: items[s])
    return k, items[k]


def evaluate_limits(
    limits: Sequence[Limit],
    book: PositionBook,
    *,
    var: RiskMeasure | None = None,
    factor_betas: Mapping[str, float] | None = None,
    liquidity: LiquidityProfile | None = None,
    nav_history: Sequence[float] | None = None,
) -> BreachReport:
    """Evaluate ``limits`` as of now.  Inputs a limit needs but that are missing raise
    ``ValueError`` naming the argument.  ``nav_history`` is the NAV path up to and including
    today (oldest first)."""
    mv = book.market_values()
    exp = exposure_report(book)
    out: list[LimitResult] = []
    for lim in limits:
        subject: str | None = None
        if lim.kind == "gross":
            value = exp.leverage
        elif lim.kind == "net":
            value = abs(exp.net_leverage)
        elif lim.kind == "single_name":
            subject, value = _worst(
                {s: abs(v) / book.nav for s, v in mv.items()}, lim.scope, "name"
            )
        elif lim.kind == "sector":
            vals = {
                k: (b.gross if lim.basis == "gross" else abs(b.net)) / book.nav
                for k, b in exp.by_sector.items()
            }
            subject, value = _worst(vals, lim.scope, "sector")
        elif lim.kind == "factor_beta":
            if factor_betas is None:
                raise ValueError("factor_betas is required for factor_beta limits")
            assert lim.scope is not None
            if lim.scope not in factor_betas:
                raise ValueError(f"factor {lim.scope!r} is not in factor_betas")
            subject, value = lim.scope, abs(_fin("factor_betas", factor_betas[lim.scope]))
        elif lim.kind == "var":
            if var is None:
                raise ValueError("var is required for var limits")
            value = var.var
        elif lim.kind == "liquidity":
            if liquidity is None:
                raise ValueError("liquidity is required for liquidity limits")
            assert lim.horizon_days is not None
            value = liquidity.fraction_liquidated(lim.horizon_days)
        else:  # drawdown
            if nav_history is None or len(nav_history) == 0:
                raise ValueError("nav_history is required for drawdown limits")
            hist = [_fin("nav_history", v) for v in nav_history]
            if min(hist) <= 0:
                raise ValueError("nav_history must be positive")
            value = 1.0 - hist[-1] / max(hist)
        if lim.direction == "max":
            breach = value > lim.bound
            warn = value > lim.warn_fraction * lim.bound
            util = value / lim.bound if lim.bound > 0 else (math.inf if value > 0 else 0.0)
        else:
            breach = value < lim.bound
            warn = value < lim.bound / lim.warn_fraction
            util = lim.bound / value if value > 0 else math.inf
        status = "breach" if breach else "warning" if warn else "ok"
        out.append(LimitResult(lim.name, lim.kind, subject, value, lim.bound, util, status))
    return BreachReport(tuple(out))
