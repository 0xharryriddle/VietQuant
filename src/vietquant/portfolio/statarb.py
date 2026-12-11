"""Out-of-sample factor residuals and Ornstein–Uhlenbeck signals for statistical arbitrage.

Residual construction follows Avellaneda and Lee ("Statistical arbitrage in the US equities
market", *Quantitative Finance* 10(7), 2010) as used by Guijarro-Ordonez, Pelger and Zanotti
("Deep Learning Statistical Arbitrage", *Management Science* 72(9), 2026):

* at bar ``t`` the correlation matrix of the last ``window`` returns gives ``K`` eigenvectors
  ``v_k``; the *eigenportfolio* ``k`` holds ``v_{ik} / σ_i`` of asset ``i`` (``σ_i`` its
  window volatility), so its returns ``F_k`` are uncorrelated in the window;
* loadings ``β_{ik} = Cov(r_i, F_k) / Var(F_k)`` over the same window;
* the composition matrix ``Φ_t = I − β Ω`` (``Ω`` the ``K × N`` eigenportfolio weights) maps
  asset returns to residual returns, and the residual of bar ``t + 1`` is ``Φ_t r_{t+1}``,
  i.e. it uses loadings estimated *before* that return (out of sample).

A residual allocation ``w^ε`` held over ``(t, t + 1]`` is the asset portfolio ``Φ_t' w^ε``.

:func:`ou_signals` fits an AR(1) to the cumulative residual of the last ``lookback`` bars, as in
Avellaneda and Lee's s-score: with ``X_{l+1} = a + b X_l + e``, the equilibrium is ``m = a / (1
− b)``, the stationary std ``σ_eq = sd(e) / sqrt(1 − b²)``, ``s = (X_L − m) / σ_eq`` and the
half-life ``−ln 2 / ln b`` (bars).  ``b`` outside ``(0, 1)`` means no usable mean reversion:
``s = 0`` and the half-life is ``inf``.

On top of these pieces sit the models behind the ``stat_arb_pca`` and ``pairs_trading`` engine
strategies (:mod:`vietquant.backtest.statarb`):

* :class:`StatArbModel` runs the residual reversion one bar at a time (PCA or ETF-factor
  residuals with out-of-sample loadings, s-score state machine, mean-reversion speed and cost
  filters, dollar-neutral hedged weights); :func:`stat_arb_weights` is its batch form.
* :func:`select_pairs` picks pairs from a formation window by Gatev, Goetzmann and Rouwenhorst's
  distance or by Engle-Granger cointegration with a Benjamini-Hochberg guard;
  :func:`pair_bands` gives z-score, Bertram or Leung-Li levels, :func:`pair_position` the state
  machine and :class:`OnlineHedge` a causal Kalman hedge ratio.

Everything here is causal: a bar's output depends on that bar and earlier ones only.  The
statistics of a selected pair are formation-window (in-sample) estimates; trading with them
afterwards is the out-of-sample part.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from vietquant.numerics import LinAlgError, lstsq
from vietquant.portfolio._linalg import jacobi_eigh
from vietquant.stats.bootstrap import benjamini_hochberg
from vietquant.stats.cointegration import engle_granger
from vietquant.stats.meanreversion import (
    OUFit,
    SScoreRules,
    bertram_optimal_return,
    fit_ou_mle,
    leung_li_thresholds,
)

Matrix = list[list[float]]


def _int(value: object, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _pos(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not value > 0.0:
        raise ValueError(f"{name} must be a positive finite number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _nonneg(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not value >= 0.0:
        raise ValueError(f"{name} must be a non-negative finite number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a non-negative finite number")
    return float(value)


def _composition(window: Sequence[Sequence[float]], n_factors: int) -> Matrix:
    """``Φ = I − β Ω`` from the returns of one window (rows = bars)."""
    t, n = len(window), len(window[0])
    means = [math.fsum(r[i] for r in window) / t for i in range(n)]
    dev = [[r[i] - means[i] for i in range(n)] for r in window]
    sds = [math.sqrt(math.fsum(d[i] * d[i] for d in dev) / (t - 1)) for i in range(n)]
    if n_factors == 0:
        return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    if min(sds) <= 0.0:
        raise ValueError("an asset has zero variance in the estimation window")
    corr = [
        [math.fsum(d[i] * d[j] for d in dev) / ((t - 1) * sds[i] * sds[j]) for j in range(n)]
        for i in range(n)
    ]
    _, vectors = jacobi_eigh(corr)
    top = list(range(n - 1, n - 1 - n_factors, -1))  # eigenvalues ascend
    omega = [[vectors[i][k] / sds[i] for i in range(n)] for k in top]
    factors = [
        [math.fsum(w * r for w, r in zip(row, bar, strict=True)) for row in omega] for bar in window
    ]
    f_means = [math.fsum(f[k] for f in factors) / t for k in range(n_factors)]
    f_dev = [[f[k] - f_means[k] for k in range(n_factors)] for f in factors]
    f_var = [math.fsum(f[k] ** 2 for f in f_dev) for k in range(n_factors)]
    beta = [
        [
            math.fsum(d[i] * f[k] for d, f in zip(dev, f_dev, strict=True)) / f_var[k]
            if f_var[k] > 0
            else 0.0
            for k in range(n_factors)
        ]
        for i in range(n)
    ]
    return [
        [
            (1.0 if i == j else 0.0) - math.fsum(beta[i][k] * omega[k][j] for k in range(n_factors))
            for j in range(n)
        ]
        for i in range(n)
    ]


def pca_residuals(
    returns: Sequence[Sequence[float]],
    *,
    n_factors: int = 2,
    window: int = 120,
    refit_every: int = 1,
) -> tuple[list[list[float] | None], list[Matrix | None]]:
    """Out-of-sample residual returns and composition matrices for a ``T × N`` return matrix.

    ``compositions[t]`` is ``Φ_t`` estimated from bars ``t − window + 1 .. t`` (re-estimated every
    ``refit_every`` bars, held in between); ``residuals[t + 1] = Φ_t r_{t+1}``.  Both are
    ``None`` until a full window is available.
    """
    rows = [[float(v) for v in r] for r in returns]
    if not rows or any(len(r) != len(rows[0]) for r in rows):
        raise ValueError("returns must be a non-empty rectangular matrix")
    if not all(math.isfinite(v) for r in rows for v in r):
        raise ValueError("returns must be finite")
    n = len(rows[0])
    if isinstance(n_factors, bool) or not isinstance(n_factors, int) or not 0 <= n_factors < n:
        raise ValueError(f"n_factors must be an integer in [0, {n - 1}]")
    if isinstance(window, bool) or not isinstance(window, int) or window < max(3, n_factors + 2):
        raise ValueError("window must be an integer of at least max(3, n_factors + 2) bars")
    if isinstance(refit_every, bool) or not isinstance(refit_every, int) or refit_every < 1:
        raise ValueError("refit_every must be a positive integer")
    comps: list[Matrix | None] = [None] * len(rows)
    resid: list[list[float] | None] = [None] * len(rows)
    current: Matrix | None = None
    for t in range(window - 1, len(rows)):
        if current is None or (t - window + 1) % refit_every == 0:
            current = _composition(rows[t - window + 1 : t + 1], n_factors)
        comps[t] = current
        if t + 1 < len(rows):
            r = rows[t + 1]
            resid[t + 1] = [
                math.fsum(p * x for p, x in zip(row, r, strict=True)) for row in current
            ]
    return resid, comps


def _ou_ar1(xs: Sequence[float]) -> tuple[float, float, float] | None:
    """``(s_score, b, sigma_eq)`` of the AR(1) fit of ``xs``, or ``None`` without mean reversion."""
    if len(xs) < 4:
        return None
    prev, nxt = xs[:-1], xs[1:]
    n = len(prev)
    mx, my = math.fsum(prev) / n, math.fsum(nxt) / n
    sxx = math.fsum((x - mx) ** 2 for x in prev)
    if sxx <= 1e-30:
        return None
    b = math.fsum((x - mx) * (y - my) for x, y in zip(prev, nxt, strict=True)) / sxx
    if not 0.0 < b < 1.0:
        return None
    a = my - b * mx
    resid = [y - a - b * x for x, y in zip(prev, nxt, strict=True)]
    var_e = math.fsum(e * e for e in resid) / max(n - 2, 1)
    sigma_eq = math.sqrt(var_e / (1.0 - b * b))
    if sigma_eq <= 0.0:
        return None
    return (xs[-1] - a / (1.0 - b)) / sigma_eq, b, sigma_eq


def ou_signals(cumulative: Sequence[float], *, half_life_cap: float = 1e6) -> tuple[float, float]:
    """``(s_score, half_life)`` of one cumulative-residual window (see the module docstring)."""
    fit = _ou_ar1([float(v) for v in cumulative])
    if fit is None:
        return 0.0, math.inf
    s, b, _ = fit
    return s, min(-math.log(2.0) / math.log(b), half_life_cap)


def residual_signals(
    residuals: Sequence[Sequence[float] | None], *, lookback: int = 30
) -> list[tuple[list[float], list[float]] | None]:
    """Per bar the s-scores and half-lives of every asset over the last ``lookback`` residuals.

    ``None`` until ``lookback`` residuals exist.  The cumulative residual starts at ``0`` at the
    beginning of each window, so a bar's signal uses residuals up to that bar only.
    """
    if isinstance(lookback, bool) or not isinstance(lookback, int) or lookback < 5:
        raise ValueError("lookback must be an integer >= 5")
    out: list[tuple[list[float], list[float]] | None] = []
    for t in range(len(residuals)):
        window = residuals[max(0, t - lookback + 1) : t + 1]
        if len(window) < lookback or any(r is None for r in window):
            out.append(None)
            continue
        n = len(window[0])  # type: ignore[arg-type]
        scores, lives = [], []
        for i in range(n):
            total, path = 0.0, []
            for r in window:
                total += r[i]  # type: ignore[index]
                path.append(total)
            s, h = ou_signals(path)
            scores.append(s)
            lives.append(h)
        out.append((scores, lives))
    return out


# ---------------------------------------------------------------------------------------------
# Avellaneda-Lee residual reversion as a streaming model
# ---------------------------------------------------------------------------------------------
def _etf_composition(window: Sequence[Sequence[float]], factors: Sequence[int]) -> Matrix:
    """``Φ = I − β Ω`` for factor assets ``factors`` (ETF returns): row ``i`` of a traded asset
    is ``e_i − Σ_k β_ik e_{f_k}`` with ``β`` the OLS slopes of its window returns on the factor
    returns (intercept fitted, then dropped); rows of the factor assets are zero."""
    n = len(window[0])
    design = [[1.0, *(bar[f] for f in factors)] for bar in window]
    out = [[0.0] * n for _ in range(n)]
    for i in range(n):
        if i in factors:
            continue
        try:
            coef = lstsq(design, [bar[i] for bar in window])
        except LinAlgError as exc:
            raise ValueError("the factor returns are collinear in the estimation window") from exc
        out[i][i] = 1.0
        for k, f in enumerate(factors):
            out[i][f] -= coef[1 + k]
    return out


@dataclass(frozen=True, slots=True)
class StatArbStep:
    """One bar of :class:`StatArbModel`.

    ``ready`` is false until ``window + lookback`` return rows were seen; then ``positions`` are
    the residual positions (+1 long, -1 short, 0 flat) held after this bar, ``weights`` the asset
    portfolio ``Φ' w`` that holds them (fractions of equity per asset, decided at this bar's
    close), and ``sscores`` / ``half_lives`` (bars) the signals that produced them.
    """

    ready: bool
    positions: tuple[int, ...]
    weights: tuple[float, ...]
    sscores: tuple[float, ...]
    half_lives: tuple[float, ...]


class StatArbModel:
    """Avellaneda-Lee residual reversion, one bar at a time (causal by construction).

    Every bar :meth:`update` takes the return row of all assets.  The residual of the new bar is
    ``Φ r`` with the composition ``Φ`` estimated *before* that bar (PCA eigenportfolios as in
    :func:`pca_residuals`, or ``factor_columns`` ETF regressions); ``Φ`` is re-estimated every
    ``refit_every`` bars from the last ``window`` returns.  The cumulative residuals of the last
    ``lookback`` bars give each asset's s-score (:func:`ou_signals`).  The state machine is that
    of :func:`vietquant.stats.meanreversion.sscore_positions` with ``rules``: open a long at
    ``s < -buy_open`` and a short at ``s > sell_open``, close a short below ``close_short`` and a
    long above ``-close_long``.  A fit without mean reversion (``b`` outside ``(0, 1)``) has
    ``s = 0``, which closes any position.

    Entry filters: the half-life must not exceed ``ln 2 · periods_per_year / kappa_min`` bars
    (Avellaneda-Lee keep ``kappa > 8.4`` at 252 days, a mean-reversion time under 30 days), and
    the expected move to the exit level, ``(|s| − exit level) σ_eq``, must cover ``min_edge``
    times the round-trip cost ``2 · cost_bps · 1e-4 · Σ_j |Φ_ij|`` (the stock plus its hedge
    legs).  ``cost_bps = 0`` switches the cost filter off.

    Sizing: every open residual holds ``gross / n_traded`` of equity (``n_traded`` the assets
    that are not factors), mapped to assets with ``Φ'``, so each stock is hedged by the factor
    portfolios exactly as in the paper.  ``dollar_neutral`` then scales the heavier side down
    until long and short exposure are equal (an implementation choice, not the paper's).
    """

    def __init__(
        self,
        n_assets: int,
        *,
        n_factors: int | None = 3,
        factor_columns: Sequence[int] | None = None,
        window: int = 252,
        refit_every: int = 5,
        lookback: int = 60,
        rules: SScoreRules | None = None,
        kappa_min: float = 8.4,
        periods_per_year: float = 252.0,
        cost_bps: float = 5.0,
        min_edge: float = 1.0,
        gross: float = 1.0,
        dollar_neutral: bool = True,
    ) -> None:
        n_assets = _int(n_assets, "n_assets", 2)
        if factor_columns is None:
            if n_factors is None:
                raise ValueError("give n_factors (PCA) or factor_columns (ETF factors)")
            n_factors = _int(n_factors, "n_factors", 1)
            if n_factors >= n_assets:
                raise ValueError("n_factors must be smaller than the number of assets")
            self._factors: tuple[int, ...] | None = None
            self._k = n_factors
        else:
            cols = tuple(_int(c, "factor_columns", 0) for c in factor_columns)
            if not cols or len(set(cols)) != len(cols) or max(cols) >= n_assets:
                raise ValueError("factor_columns must be distinct asset indices")
            if len(cols) >= n_assets:
                raise ValueError("at least one asset must be traded besides the factors")
            self._factors = cols
            self._k = len(cols)
        self._window = _int(window, "window", max(3, self._k + 3))
        self._refit = _int(refit_every, "refit_every")
        self._lookback = _int(lookback, "lookback", 8)
        self._rules = SScoreRules() if rules is None else rules
        for name in ("buy_open", "sell_open", "close_short", "close_long"):
            if not math.isfinite(getattr(self._rules, name)):
                raise ValueError(f"rules.{name} must be finite")
        if (
            self._rules.close_short >= self._rules.sell_open
            or self._rules.close_long >= self._rules.buy_open
        ):
            raise ValueError("close thresholds must be inside the opening thresholds")
        self._max_half_life = (
            math.log(2.0)
            * _pos(periods_per_year, "periods_per_year")
            / _pos(kappa_min, "kappa_min")
        )
        self._cost = _nonneg(cost_bps, "cost_bps") * 1e-4
        self._min_edge = _nonneg(min_edge, "min_edge")
        self._gross = _pos(gross, "gross")
        self._dollar_neutral = bool(dollar_neutral)
        self._n = n_assets
        self._traded = [
            i for i in range(n_assets) if self._factors is None or i not in self._factors
        ]
        self._rows: deque[list[float]] = deque(maxlen=self._window)
        self._resid: deque[list[float]] = deque(maxlen=self._lookback)
        self._phi: Matrix | None = None
        self._phi_gross: list[float] = []
        self._seen = 0
        self._positions = [0] * n_assets

    @property
    def window(self) -> int:
        return self._window

    @property
    def lookback(self) -> int:
        return self._lookback

    @property
    def composition(self) -> Matrix | None:
        """The current ``Φ`` (``None`` before the first window is complete)."""
        return self._phi

    def _compose(self, rows: list[list[float]]) -> Matrix:
        if self._factors is None:
            return _composition(rows, self._k)
        return _etf_composition(rows, self._factors)

    def update(self, returns: Sequence[float]) -> StatArbStep:
        """Absorb one return row (all assets, same bar) and return the state after it."""
        r = [float(v) for v in returns]
        if len(r) != self._n or not all(math.isfinite(v) for v in r):
            raise ValueError(f"returns must be {self._n} finite numbers")
        if self._phi is not None:
            self._resid.append(
                [math.fsum(p * x for p, x in zip(row, r, strict=True)) for row in self._phi]
            )
        self._rows.append(r)
        self._seen += 1
        if len(self._rows) == self._window and (
            self._phi is None or (self._seen - self._window) % self._refit == 0
        ):
            self._phi = self._compose(list(self._rows))
            self._phi_gross = [math.fsum(abs(v) for v in row) for row in self._phi]
        if self._phi is None or len(self._resid) < self._lookback:
            zeros = (0.0,) * self._n
            return StatArbStep(False, (0,) * self._n, zeros, zeros, (math.inf,) * self._n)
        scores = [0.0] * self._n
        lives = [math.inf] * self._n
        sigmas = [0.0] * self._n
        for i in self._traded:
            total, path = 0.0, []
            for row in self._resid:
                total += row[i]
                path.append(total)
            fit = _ou_ar1(path)
            if fit is not None:
                scores[i], b, sigmas[i] = fit
                lives[i] = -math.log(2.0) / math.log(b)
        rule = self._rules
        for i in self._traded:
            s, held = scores[i], self._positions[i]
            if held == 1 and s > -rule.close_long:
                held = 0
            elif held == -1 and s < rule.close_short:
                held = 0
            elif held == 0:
                want = 1 if s < -rule.buy_open else -1 if s > rule.sell_open else 0
                if want and self._admissible(i, want, s, lives[i], sigmas[i]):
                    held = want
            self._positions[i] = held
        return StatArbStep(
            True,
            tuple(self._positions),
            self._asset_weights(),
            tuple(scores),
            tuple(lives),
        )

    def _admissible(self, i: int, side: int, s: float, life: float, sigma_eq: float) -> bool:
        if life > self._max_half_life:
            return False
        if self._cost <= 0.0 or self._min_edge <= 0.0:
            return True
        exit_level = -self._rules.close_long if side == 1 else self._rules.close_short
        edge = abs(s - exit_level) * sigma_eq
        return edge >= self._min_edge * 2.0 * self._cost * self._phi_gross[i]

    def _asset_weights(self) -> tuple[float, ...]:
        size = self._gross / len(self._traded)
        assert self._phi is not None
        weights = [0.0] * self._n
        for i in self._traded:
            if self._positions[i]:
                w = size * self._positions[i]
                for j, phi in enumerate(self._phi[i]):
                    weights[j] += w * phi
        if self._dollar_neutral:
            longs = math.fsum(w for w in weights if w > 0.0)
            shorts = -math.fsum(w for w in weights if w < 0.0)
            if longs > 0.0 and shorts > 0.0:
                if longs > shorts:
                    weights = [w * shorts / longs if w > 0.0 else w for w in weights]
                else:
                    weights = [w * longs / shorts if w < 0.0 else w for w in weights]
        return tuple(weights)


def stat_arb_weights(
    returns: Sequence[Sequence[float]], **options: Any
) -> list[tuple[float, ...] | None]:
    """Asset weights of :class:`StatArbModel` for a ``T × N`` return matrix (``None`` while it
    warms up).  ``weights[t]`` is decided at the close of bar ``t`` and earns the return of bar
    ``t + 1``; it depends on ``returns[: t + 1]`` only.  ``options`` are the model's keywords."""
    rows = [list(r) for r in returns]
    if not rows:
        raise ValueError("returns must be a non-empty matrix")
    model = StatArbModel(len(rows[0]), **options)
    out: list[tuple[float, ...] | None] = []
    for row in rows:
        step = model.update(row)
        out.append(step.weights if step.ready else None)
    return out


# ---------------------------------------------------------------------------------------------
# Pairs: selection, bands, hedge
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Pair:
    """A selected pair with its formation-period statistics.

    The spread is ``log P_a − alpha − beta log P_b``; ``spread_mean`` and ``spread_std`` are its
    mean and (sample) standard deviation over the formation window, ``ou`` the exact-likelihood
    OU fit of the formation spread in bars (``None`` when it shows no mean reversion), and
    ``half_life`` its half-life in bars.  ``distance`` (sum of squared deviations of the
    normalised prices) is set for ``method="ssd"``, ``pvalue`` (Engle-Granger, MacKinnon, two
    orderings Bonferroni-corrected) for ``method="coint"``.
    """

    a: str
    b: str
    beta: float
    alpha: float
    spread_mean: float
    spread_std: float
    method: str
    distance: float | None = None
    pvalue: float | None = None
    ou: OUFit | None = None

    @property
    def half_life(self) -> float | None:
        return None if self.ou is None else self.ou.half_life


def select_pairs(
    prices: Mapping[str, Sequence[float]],
    *,
    method: Literal["ssd", "coint"] = "coint",
    top: int = 10,
    fdr: float | None = 0.05,
    groups: Mapping[str, str] | None = None,
    max_uses: int = 1,
    min_half_life: float | None = None,
    max_half_life: float | None = None,
    trend: Literal["c", "n"] = "c",
    lags: int | None = 1,
) -> list[Pair]:
    """Choose up to ``top`` pairs from the prices of one formation window.

    ``prices`` maps a symbol to its price series (equal lengths, positive); only data inside the
    formation window may be passed, the statistics in the result are in-sample.

    * ``"ssd"``: Gatev, Goetzmann and Rouwenhorst (*Review of Financial Studies* 19(3), 2006).
      Prices are normalised to 1 at the start of the window and pairs are ranked by the sum of
      squared differences.  The distance has no null distribution, so any universe yields its
      ``top`` pairs, random walks included.  The trading spread is the log-price difference
      (``beta = 1``), centred on its formation mean.
    * ``"coint"``: Engle-Granger on log prices for every pair in both orderings
      (:func:`vietquant.stats.cointegration.engle_granger`; ``trend`` is ``"c"`` (constant) or
      ``"n"`` (none), ``lags`` as there;
      ``lags=None`` picks the lag by AIC).  A pair's p-value is the smaller of the two,
      doubled (Bonferroni for the two orderings).  ``fdr`` is the false discovery rate of the
      Benjamini-Hochberg step-up over **all** pairs tested (:func:`vietquant.stats.bootstrap.
      benjamini_hochberg`), so a universe of random walks yields no pairs at the usual rate;
      ``fdr=None`` switches the guard off and ranks by p-value.  Pairs with a hedge ratio
      ``beta <= 0`` are dropped.

    ``groups`` maps a symbol to a sector label and keeps only pairs inside one sector (symbols
    without a label are left out).  ``max_uses`` caps how many pairs one symbol may join.
    ``min_half_life`` / ``max_half_life`` (bars) keep pairs whose formation spread has an OU fit
    with a half-life in that range.  Returns pairs ordered by the method's rank.
    """
    if method not in ("ssd", "coint"):
        raise ValueError("method must be 'ssd' or 'coint'")
    if trend not in ("c", "n"):
        raise ValueError("trend must be 'c' or 'n'")
    top = _int(top, "top")
    max_uses = _int(max_uses, "max_uses")
    if fdr is not None and not 0.0 < fdr < 1.0:
        raise ValueError("fdr must be strictly between 0 and 1, or None")
    names = list(prices)
    if len(names) < 2:
        raise ValueError("need at least two series")
    length = len(prices[names[0]])
    if length < 30:
        raise ValueError("a formation window needs at least 30 observations")
    logs: dict[str, list[float]] = {}
    for name in names:
        series = [float(v) for v in prices[name]]
        if len(series) != length or not all(math.isfinite(v) and v > 0.0 for v in series):
            raise ValueError(f"prices of {name!r} must be positive, finite and of equal length")
        logs[name] = [math.log(v) for v in series]
    if groups is not None:
        names = [n for n in names if n in groups]
    combos = [
        (a, b)
        for i, a in enumerate(names)
        for b in names[i + 1 :]
        if groups is None or groups[a] == groups[b]
    ]
    if not combos:
        raise ValueError("no pair satisfies the group constraint")
    candidates: list[tuple[str, str, float, float, float | None, float | None]] = []
    # (a, b, beta, alpha, distance, pvalue)
    if method == "ssd":
        norm = {n: [math.exp(v - logs[n][0]) for v in logs[n]] for n in names}
        ranked = sorted(
            (math.fsum((u - v) ** 2 for u, v in zip(norm[a], norm[b], strict=True)), a, b)
            for a, b in combos
        )
        for distance, a, b in ranked:
            candidates.append((a, b, 1.0, logs[a][0] - logs[b][0], distance, None))
    else:
        auto = None if lags is not None else "aic"
        tested: list[tuple[float, str, str, float, float]] = []
        for a, b in combos:
            best: tuple[float, str, str, float, float] | None = None
            for y, x in ((a, b), (b, a)):
                try:
                    eg = engle_granger(logs[y], logs[x], trend=trend, lags=lags, autolag=auto)
                except ValueError:
                    continue
                if best is None or eg.pvalue < best[0]:
                    beta = eg.coefficients[0]
                    alpha = eg.coefficients[1] if trend != "n" else 0.0
                    best = (eg.pvalue, y, x, beta, alpha)
            tested.append(best if best is not None else (1.0, a, b, 0.0, 0.0))
        pvalues = [min(1.0, 2.0 * t[0]) for t in tested]
        keep = [True] * len(tested) if fdr is None else benjamini_hochberg(pvalues, fdr)
        order = sorted(range(len(tested)), key=pvalues.__getitem__)
        for i in order:
            if keep[i]:
                _, y, x, beta, alpha = tested[i]
                candidates.append((y, x, beta, alpha, None, pvalues[i]))
    out: list[Pair] = []
    uses: dict[str, int] = {}
    for a, b, beta, alpha, distance, pvalue in candidates:
        if len(out) == top:
            break
        if beta <= 0.0 or uses.get(a, 0) >= max_uses or uses.get(b, 0) >= max_uses:
            continue
        spread = [ya - alpha - beta * yb for ya, yb in zip(logs[a], logs[b], strict=True)]
        mean = math.fsum(spread) / length
        std = math.sqrt(math.fsum((v - mean) ** 2 for v in spread) / (length - 1))
        if std <= 0.0:
            continue
        try:
            ou: OUFit | None = fit_ou_mle(spread)
        except ValueError:
            ou = None
        if (min_half_life is not None or max_half_life is not None) and ou is None:
            continue
        if ou is not None and (
            (min_half_life is not None and ou.half_life < min_half_life)
            or (max_half_life is not None and ou.half_life > max_half_life)
        ):
            continue
        out.append(Pair(a, b, beta, alpha, mean, std, method, distance, pvalue, ou))
        uses[a] = uses.get(a, 0) + 1
        uses[b] = uses.get(b, 0) + 1
    return out


@dataclass(frozen=True, slots=True)
class PairBands:
    """Entry and exit levels of a pair's z-score ``z = (spread − mean) / std`` (formation
    statistics): open a long spread at ``z <= long_entry`` and a short at ``z >= short_entry``,
    close a long at ``z >= long_exit`` and a short at ``z <= short_exit``."""

    long_entry: float
    long_exit: float
    short_entry: float
    short_exit: float
    method: str


def pair_bands(
    pair: Pair,
    method: Literal["zscore", "bertram", "leung_li"] = "zscore",
    *,
    entry_z: float = 2.0,
    exit_z: float = 0.0,
    cost: float = 0.0,
    rate: float = 0.0,
) -> PairBands:
    """Entry and exit levels for ``pair``.

    ``"zscore"``: open at ``|z| >= entry_z`` (Gatev et al. use 2), close at ``|z| <= exit_z``
    (0 = when the spread crosses its mean).  ``"bertram"``: the symmetric levels about the OU
    mean that maximise the return rate per unit time (Bertram, *Physica A* 389(11), 2010; see
    :func:`~vietquant.stats.meanreversion.bertram_optimal_return`).  ``"leung_li"``: the optimal
    double stopping levels with discount ``rate`` per bar (Leung and Li, *Int. J. Theor. Appl.
    Finance* 18(3), 2015; :func:`~vietquant.stats.meanreversion.leung_li_thresholds`), mirrored
    about the OU mean for the short side.  ``cost`` is the cost of one trade of the pair (both
    legs, one side) in spread units; Bertram pays it twice per cycle.  The optimal levels
    need a positive cost and an OU fit of the formation spread, otherwise ``ValueError``
    (``NoProfitableEntryError`` when no entry pays).
    """
    if method == "zscore":
        entry, exit_ = _pos(entry_z, "entry_z"), _nonneg(exit_z, "exit_z")
        if exit_ >= entry:
            raise ValueError("exit_z must be smaller than entry_z")
        return PairBands(-entry, -exit_, entry, exit_, "zscore")
    if method not in ("bertram", "leung_li"):
        raise ValueError("method must be 'zscore', 'bertram' or 'leung_li'")
    if pair.ou is None:
        raise ValueError("the formation spread shows no mean reversion: no OU fit")
    if not cost > 0.0:
        raise ValueError(f"{method} bands need a positive cost")
    ou = pair.ou

    def z(level: float) -> float:
        return (level - pair.spread_mean) / pair.spread_std

    if method == "bertram":
        b = bertram_optimal_return(ou.kappa, ou.sigma, ou.theta, 2.0 * cost)
        lo, hi = b.entry, b.exit
        return PairBands(z(lo), z(hi), z(hi), z(lo), "bertram")
    ll = leung_li_thresholds(ou.kappa, ou.theta, ou.sigma, _pos(rate, "rate"), cost)
    mirror = 2.0 * ou.theta
    return PairBands(z(ll.entry), z(ll.exit), z(mirror - ll.entry), z(mirror - ll.exit), "leung_li")


def pair_position(position: int, z: float, bands: PairBands) -> int:
    """Position (+1 long spread, -1 short, 0 flat) after observing ``z``: exit first, then enter
    (a level pair that overlaps flips the position in one step)."""
    if position == 1 and z >= bands.long_exit:
        position = 0
    elif position == -1 and z <= bands.short_exit:
        position = 0
    if position == 0:
        if z <= bands.long_entry:
            position = 1
        elif z >= bands.short_entry:
            position = -1
    return position


@dataclass(frozen=True, slots=True)
class HedgeStep:
    """One step of :class:`OnlineHedge`: ``beta`` and ``alpha`` are the coefficients *before*
    seeing the bar's prices, ``error = y − alpha − beta x`` the one-step prediction error,
    ``std`` its standard deviation and ``z = error / std``."""

    z: float
    beta: float
    alpha: float
    error: float
    std: float


class OnlineHedge:
    """Causal Kalman filter for ``y_t = alpha_t + beta_t x_t + e_t`` with random-walk
    coefficients, one observation at a time.

    The recursion is the one behind :func:`vietquant.stats.kalman.dynamic_hedge` with fixed
    ``state_var`` (``(beta, alpha)`` increments' variances) and ``obs_var`` and a prior
    ``N(prior_state, prior_var I)`` for the state before the first observation, so with the
    same inputs it reproduces that function's ``predicted_beta`` and ``zscore``.
    """

    def __init__(
        self,
        *,
        prior_state: Sequence[float],
        state_var: Sequence[float],
        obs_var: float,
        prior_var: float = 1e-2,
    ) -> None:
        if len(prior_state) != 2 or len(state_var) != 2:
            raise ValueError("prior_state and state_var need (beta, alpha) components")
        if not all(math.isfinite(v) for v in (*prior_state, *state_var, obs_var, prior_var)):
            raise ValueError("hedge parameters must be finite")
        if min(state_var) < 0.0 or not obs_var > 0.0 or not prior_var > 0.0:
            raise ValueError("variances must be positive (state variances non-negative)")
        self._m = (float(prior_state[0]), float(prior_state[1]))
        self._p = (float(prior_var), 0.0, float(prior_var))
        self._q = (float(state_var[0]), float(state_var[1]))
        self._r = float(obs_var)

    def update(self, y: float, x: float) -> HedgeStep:
        b, a = self._m
        p11, p12, p22 = self._p
        err = y - (b * x + a)
        ph0, ph1 = p11 * x + p12, p12 * x + p22
        s = x * ph0 + ph1 + self._r
        k0, k1 = ph0 / s, ph1 / s
        i00, i01, i10, i11 = 1.0 - k0 * x, -k0, -k1 * x, 1.0 - k1
        t00, t01 = i00 * p11 + i01 * p12, i00 * p12 + i01 * p22
        t10, t11 = i10 * p11 + i11 * p12, i10 * p12 + i11 * p22
        r = self._r
        f11 = t00 * i00 + t01 * i01 + r * k0 * k0
        f12 = t00 * i10 + t01 * i11 + r * k0 * k1
        f22 = t10 * i10 + t11 * i11 + r * k1 * k1
        self._m = (b + k0 * err, a + k1 * err)
        self._p = (f11 + self._q[0], f12, f22 + self._q[1])
        std = math.sqrt(s)
        return HedgeStep(err / std, b, a, err, std)


def formation_hedge(
    pair: Pair,
    log_a: Sequence[float],
    log_b: Sequence[float],
    *,
    beta_drift: float | None = None,
) -> OnlineHedge:
    """An :class:`OnlineHedge` for ``pair`` calibrated on its formation window (``log_a`` and
    ``log_b`` are the formation log prices).  Everything it uses lies in the formation window.

    The prior is the formation OLS fit with its sampling variance and the observation noise is
    the formation residual variance.  The intercept gets no random walk and ``beta`` a slow one:
    a coefficient free to move absorbs the spread the strategy trades, so its z-score stays small
    whatever the mispricing.  ``beta_drift`` is the standard deviation of ``beta``'s step per bar;
    the default spreads ``beta``'s formation sampling variance over one formation window, so
    ``beta`` can move by about its own estimation error in that time.  No variance is fitted by
    EM: on a mean-reverting spread the likelihood is flat in them, and the fit lands on
    different variances after rounding-level changes in the input.
    """
    n = len(log_a)
    mean_x = math.fsum(log_b) / n
    sxx = math.fsum((v - mean_x) ** 2 for v in log_b)
    resid_var = pair.spread_std**2 * (n - 1) / max(n - 2, 1)
    var_beta = resid_var / sxx
    if beta_drift is None:
        drift_var = var_beta / n
    elif math.isfinite(beta_drift) and beta_drift >= 0.0:
        drift_var = beta_drift**2
    else:
        raise ValueError("beta_drift must be a finite non-negative number")
    prior_var = max(var_beta, resid_var * (1.0 / n + mean_x**2 / sxx), 1e-12)
    return OnlineHedge(
        prior_state=(pair.beta, pair.alpha),
        state_var=(drift_var, 0.0),
        obs_var=max(resid_var, 1e-12),
        prior_var=prior_var,
    )


__all__ = [
    "HedgeStep",
    "OnlineHedge",
    "Pair",
    "PairBands",
    "StatArbModel",
    "StatArbStep",
    "formation_hedge",
    "ou_signals",
    "pair_bands",
    "pair_position",
    "pca_residuals",
    "residual_signals",
    "select_pairs",
    "stat_arb_weights",
]
