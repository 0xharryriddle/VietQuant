"""LEAN-style algorithm framework: alpha, portfolio construction, risk and execution.

An :class:`AlphaModel` turns data into :class:`Insight` objects ("``AAA`` goes up about 2% over
the next 5 bars, confidence 0.6").  A :class:`PortfolioConstructionModel` turns the active
insights into target weights, :class:`RiskManagementModel` objects adjust the targets (cut a
loser, cap a sector) and an :class:`ExecutionModel` decides how the orders reach the market.
:class:`FrameworkStrategy` composes the four as an ordinary bar-engine strategy, so it runs under
``run_backtest``, ``AlgoStrategy``-style wrappers, protections and the lab.

Insights
    ``Insight(symbol, direction, magnitude, confidence, period, weight, source)``.  ``direction``
    is :class:`Direction` (+1 up, 0 flat, -1 down); ``magnitude`` is the expected absolute move
    over ``period`` as a fraction (0.02 = 2%); ``period`` is a number of strategy steps (bars) or a
    ``timedelta``; ``weight`` feeds :class:`InsightWeighting`.  An insight is *active* until
    ``period`` has passed; the latest unexpired insight of each ``(symbol, source)`` is what
    portfolio construction sees.  Every insight is *scored* when it expires: ``realized`` is the
    return from the price when it was generated to the price at expiry, ``hit`` whether the sign
    matches ``direction`` (a flat insight hits when ``|realized| <= flat_tolerance``) and
    ``magnitude_error = realized - direction * magnitude``.  The cumulative hit rate and the
    mean absolute magnitude error are recorded as the series ``insight_hit_rate`` and
    ``insight_abs_error`` (in ``BacktestResult.records``), and :meth:`FrameworkStrategy.scores` /
    :meth:`FrameworkStrategy.summary` give the full list and the summary.

Portfolio construction (weights are fractions of equity; ``gross`` is the target ``sum |w|``)
    :class:`EqualWeighting` (``dir / n * gross`` for the ``n`` symbols with a net direction),
    :class:`InsightWeighting` (proportional to ``direction * weight``), :class:`MeanVariance`
    (``vietquant.portfolio.mean_variance`` with ``mu = direction * magnitude / period`` and the
    covariance of recent returns) and :class:`BlackLitterman` (equilibrium prior from market
    weights, one absolute view per insight, view variance from the confidence).

Risk management: :class:`MaxDrawdownPerSecurity`, :class:`TrailingStop`, :class:`SectorExposureCap`.
Execution: :class:`ImmediateExecution`, :class:`VwapExecution`, :class:`PovExecution`,
:class:`SpreadGatedExecution` (the latter three use ``backtest/algos.py`` through
``AlgoStrategy``).

Causality: the framework reads only ``ctx.history`` / ``ctx.price`` / ``ctx.position`` (so it also
runs as the outer strategy of :class:`~vietquant.backtest.nested.NestedStrategy`), and orders it
places fill no earlier than the next bar.  Risk models see closing prices, so a stop is checked
once per bar close and the exit executes on the next bar.

JSON form for the lab (plugin name ``framework``): each component is a name or
``{"name": ..., **params}``; ``risk`` is one component or a list.  Floats are fine in the specs
(weights are analytics); orders and money stay ``Decimal`` in the engine.
"""

from __future__ import annotations

import dataclasses
import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import timedelta
from decimal import Decimal
from enum import IntEnum
from typing import Any, ClassVar, TypeVar

from vietquant.backtest.algos import AlgoStrategy, ExecAlgo, Pov, SpreadGated, Twap, Vwap
from vietquant.backtest.strategy import Context, Strategy
from vietquant.core.domain import Fill

__all__ = [
    "ALPHAS",
    "EXECUTIONS",
    "PORTFOLIOS",
    "RISKS",
    "AlphaModel",
    "BlackLitterman",
    "CompositeAlpha",
    "Direction",
    "EmaCrossAlpha",
    "EqualWeighting",
    "ExecutionModel",
    "FrameworkStrategy",
    "ImmediateExecution",
    "Insight",
    "InsightScore",
    "InsightWeighting",
    "MaxDrawdownPerSecurity",
    "MeanReversionAlpha",
    "MeanVariance",
    "MomentumAlpha",
    "PortfolioConstructionModel",
    "PovExecution",
    "RiskManagementModel",
    "SectorExposureCap",
    "SpreadGatedExecution",
    "TrailingStop",
    "VwapExecution",
    "spec_of",
    "summarize_insights",
]

_T = TypeVar("_T")


class Direction(IntEnum):
    """Direction of an insight."""

    DOWN = -1
    FLAT = 0
    UP = 1


def _finite(
    value: float, name: str, *, low: float | None = None, high: float | None = None
) -> float:
    if not isinstance(value, int | float) or isinstance(value, bool) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if low is not None and value < low:
        raise ValueError(f"{name} must be at least {low}")
    if high is not None and value > high:
        raise ValueError(f"{name} must be at most {high}")
    return float(value)


def _pos_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


@dataclass(frozen=True, slots=True)
class Insight:
    """A directional forecast.  ``generated_*`` and ``price`` are stamped by the framework when
    the insight is generated (leave them ``None`` when you build one)."""

    symbol: str
    direction: Direction | int
    magnitude: float | None = None
    confidence: float | None = None
    period: int | timedelta = 1
    weight: float | None = None
    source: str = ""
    generated_ns: int | None = None
    generated_step: int | None = None
    price: Decimal | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.symbol, str) or not self.symbol:
            raise ValueError("symbol must be a nonempty string")
        try:
            object.__setattr__(self, "direction", Direction(self.direction))
        except ValueError:
            raise ValueError("direction must be Direction.UP, FLAT or DOWN (1, 0, -1)") from None
        if self.magnitude is not None:
            _finite(self.magnitude, "magnitude", low=0.0)
        if self.confidence is not None:
            _finite(self.confidence, "confidence", low=0.0, high=1.0)
        if self.weight is not None:
            _finite(self.weight, "weight", low=0.0)
        if isinstance(self.period, timedelta):
            if self.period <= timedelta(0):
                raise ValueError("period must be positive")
        else:
            _pos_int(self.period, "period")

    @property
    def horizon(self) -> int | None:
        """Period in steps, ``None`` for a ``timedelta`` period."""
        return None if isinstance(self.period, timedelta) else self.period

    @property
    def per_step(self) -> float | None:
        """Expected signed return per step: ``direction * magnitude / period`` (``None`` without
        a magnitude; a ``timedelta`` period is read as one step)."""
        if self.magnitude is None:
            return None
        return int(self.direction) * self.magnitude / (self.horizon or 1)


@dataclass(frozen=True, slots=True)
class InsightScore:
    """The outcome of one expired insight (see the module docstring)."""

    symbol: str
    source: str
    direction: int
    magnitude: float | None
    confidence: float | None
    generated_ns: int
    closed_ns: int
    entry_price: Decimal
    exit_price: Decimal
    realized: float
    hit: bool
    magnitude_error: float | None


def summarize_insights(scores: Sequence[InsightScore]) -> dict[str, Any]:
    """Aggregate scores: ``count``, ``hit_rate``, ``mean_directional_return`` (``direction *
    realized`` over non-flat insights), ``mean_magnitude_error`` (bias),
    ``mean_abs_magnitude_error`` and the same per ``source`` under ``by_source``.  Entries are
    ``None`` when undefined."""

    def block(items: Sequence[InsightScore]) -> dict[str, Any]:
        directional = [s.direction * s.realized for s in items if s.direction != 0]
        errors = [s.magnitude_error for s in items if s.magnitude_error is not None]
        return {
            "count": len(items),
            "hit_rate": sum(s.hit for s in items) / len(items) if items else None,
            "mean_directional_return": math.fsum(directional) / len(directional)
            if directional
            else None,
            "mean_magnitude_error": math.fsum(errors) / len(errors) if errors else None,
            "mean_abs_magnitude_error": math.fsum(abs(e) for e in errors) / len(errors)
            if errors
            else None,
        }

    out = block(scores)
    out["by_source"] = {
        source: block([s for s in scores if s.source == source])
        for source in sorted({s.source for s in scores})
    }
    return out


# -- helpers ---------------------------------------------------------------------------------


def _closes(ctx: Context, symbol: str, n: int) -> list[float]:
    return [float(c) for c in ctx.history(symbol, n)]


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    mean = math.fsum(values) / len(values)
    var = math.fsum((v - mean) ** 2 for v in values) / max(1, len(values) - 1)
    return mean, math.sqrt(var)


def _ema(values: Sequence[float], span: int) -> float:
    alpha = 2.0 / (span + 1.0)
    out = values[0]
    for v in values[1:]:
        out += alpha * (v - out)
    return out


# -- alpha -----------------------------------------------------------------------------------


class AlphaModel(ABC):
    """Generates insights from the context.  ``update`` is called every ``alpha_every`` steps with
    the universe; return an empty list for no opinion.  It must not look past ``ctx``."""

    name: ClassVar[str] = "alpha"

    @abstractmethod
    def update(self, ctx: Context, symbols: Sequence[str]) -> list[Insight]: ...


@dataclass(frozen=True, slots=True)
class MomentumAlpha(AlphaModel):
    """Trailing return over ``lookback`` steps: ``UP`` above ``+threshold``, ``DOWN`` below
    ``-threshold``, ``FLAT`` in between.  ``magnitude`` is ``|return| * period / lookback`` (the
    trend continued at the same pace), ``confidence`` is not set."""

    lookback: int = 20
    period: int = 5
    threshold: float = 0.0
    source: str = "momentum"
    name: ClassVar[str] = "momentum"

    def __post_init__(self) -> None:
        _pos_int(self.lookback, "lookback")
        _pos_int(self.period, "period")
        _finite(self.threshold, "threshold", low=0.0)

    def update(self, ctx: Context, symbols: Sequence[str]) -> list[Insight]:
        out = []
        for symbol in symbols:
            closes = _closes(ctx, symbol, self.lookback + 1)
            if len(closes) < self.lookback + 1:
                continue
            ret = closes[-1] / closes[0] - 1.0
            direction = (
                Direction.UP
                if ret > self.threshold
                else Direction.DOWN
                if ret < -self.threshold
                else Direction.FLAT
            )
            out.append(
                Insight(
                    symbol,
                    direction,
                    abs(ret) * self.period / self.lookback,
                    period=self.period,
                    source=self.source,
                )
            )
        return out


@dataclass(frozen=True, slots=True)
class EmaCrossAlpha(AlphaModel):
    """``UP`` while the ``fast`` EMA is above the ``slow`` EMA, else ``DOWN``.  The EMAs are
    seeded on the last ``3 * slow`` closes (needs that much history).  ``magnitude`` is the
    relative gap of the two averages."""

    fast: int = 10
    slow: int = 30
    period: int = 5
    source: str = "ema_cross"
    name: ClassVar[str] = "ema_cross"

    def __post_init__(self) -> None:
        _pos_int(self.fast, "fast")
        _pos_int(self.slow, "slow")
        _pos_int(self.period, "period")
        if self.fast >= self.slow:
            raise ValueError("fast must be smaller than slow")

    def update(self, ctx: Context, symbols: Sequence[str]) -> list[Insight]:
        need = 3 * self.slow
        out = []
        for symbol in symbols:
            closes = _closes(ctx, symbol, need)
            if len(closes) < need:
                continue
            fast, slow = _ema(closes, self.fast), _ema(closes, self.slow)
            out.append(
                Insight(
                    symbol,
                    Direction.UP if fast > slow else Direction.DOWN,
                    abs(fast / slow - 1.0),
                    period=self.period,
                    source=self.source,
                )
            )
        return out


@dataclass(frozen=True, slots=True)
class MeanReversionAlpha(AlphaModel):
    """Z-score of the close against its ``window`` mean: ``DOWN`` above ``entry_z``, ``UP`` below
    ``-entry_z``, ``FLAT`` otherwise.  ``magnitude`` is the distance back to the mean as a
    fraction of the price; ``confidence`` is ``min(1, |z| / (2 * entry_z))``."""

    window: int = 20
    entry_z: float = 1.0
    period: int = 5
    source: str = "mean_reversion"
    name: ClassVar[str] = "mean_reversion"

    def __post_init__(self) -> None:
        if isinstance(self.window, bool) or not isinstance(self.window, int) or self.window < 3:
            raise ValueError("window must be an integer of at least 3")
        _finite(self.entry_z, "entry_z", low=1e-12)
        _pos_int(self.period, "period")

    def update(self, ctx: Context, symbols: Sequence[str]) -> list[Insight]:
        out = []
        for symbol in symbols:
            closes = _closes(ctx, symbol, self.window)
            if len(closes) < self.window:
                continue
            mean, std = _mean_std(closes)
            if std <= 0:
                out.append(Insight(symbol, Direction.FLAT, period=self.period, source=self.source))
                continue
            z = (closes[-1] - mean) / std
            if abs(z) < self.entry_z:
                out.append(Insight(symbol, Direction.FLAT, period=self.period, source=self.source))
                continue
            out.append(
                Insight(
                    symbol,
                    Direction.DOWN if z > 0 else Direction.UP,
                    abs(closes[-1] - mean) / closes[-1],
                    min(1.0, abs(z) / (2.0 * self.entry_z)),
                    self.period,
                    source=self.source,
                )
            )
        return out


@dataclass(frozen=True, slots=True)
class CompositeAlpha(AlphaModel):
    """Several alphas side by side: their insights are concatenated (each keeps its ``source``,
    so portfolio construction nets them per symbol)."""

    alphas: tuple[Any, ...] = ()
    name: ClassVar[str] = "composite"

    def __post_init__(self) -> None:
        if not self.alphas:
            raise ValueError("alphas must not be empty")
        object.__setattr__(
            self, "alphas", tuple(_build("alpha", ALPHAS, AlphaModel, a) for a in self.alphas)
        )

    def update(self, ctx: Context, symbols: Sequence[str]) -> list[Insight]:
        return [i for a in self.alphas for i in a.update(ctx, symbols)]


# -- portfolio construction ------------------------------------------------------------------


class PortfolioConstructionModel(ABC):
    """Active insights (latest unexpired per ``(symbol, source)``, sorted) to target weights.

    ``targets`` returns ``{symbol: weight}`` (a symbol that is absent is flat), or ``None`` for
    "no decision now" (not enough history): the previous targets stay."""

    name: ClassVar[str] = "portfolio"

    @abstractmethod
    def targets(self, ctx: Context, insights: Sequence[Insight]) -> dict[str, float] | None: ...


def _net_scores(insights: Sequence[Insight], weight_of: Any) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ins in insights:
        scores[ins.symbol] = scores.get(ins.symbol, 0.0) + int(ins.direction) * weight_of(ins)
    return scores


def _clip_weights(weights: dict[str, float], max_weight: float) -> dict[str, float]:
    return {s: max(-max_weight, min(max_weight, w)) for s, w in weights.items() if w != 0.0}


def _check_pcm(gross: float, max_weight: float) -> None:
    _finite(gross, "gross", low=1e-12)
    _finite(max_weight, "max_weight", low=1e-12)


@dataclass(frozen=True, slots=True)
class EqualWeighting(PortfolioConstructionModel):
    """Every symbol with a net direction gets ``direction * gross / n`` (``n`` such symbols),
    capped at ``max_weight`` each.  A symbol whose insights cancel is flat.  Shorts are dropped
    unless ``allow_short``."""

    gross: float = 1.0
    max_weight: float = 1.0
    allow_short: bool = False
    name: ClassVar[str] = "equal"

    def __post_init__(self) -> None:
        _check_pcm(self.gross, self.max_weight)

    def targets(self, ctx: Context, insights: Sequence[Insight]) -> dict[str, float] | None:
        net = _net_scores(insights, lambda _: 1.0)
        signs = {s: (1 if v > 0 else -1) for s, v in net.items() if v != 0}
        if not self.allow_short:
            signs = {s: d for s, d in signs.items() if d > 0}
        if not signs:
            return {}
        share = self.gross / len(signs)
        return _clip_weights({s: d * share for s, d in sorted(signs.items())}, self.max_weight)


@dataclass(frozen=True, slots=True)
class InsightWeighting(PortfolioConstructionModel):
    """Proportional to ``direction * weight`` (insight ``weight``, else ``confidence``, else 1),
    netted per symbol and scaled so that ``sum |w| = gross`` before the ``max_weight`` cap."""

    gross: float = 1.0
    max_weight: float = 1.0
    allow_short: bool = False
    name: ClassVar[str] = "insight_weighted"

    def __post_init__(self) -> None:
        _check_pcm(self.gross, self.max_weight)

    def targets(self, ctx: Context, insights: Sequence[Insight]) -> dict[str, float] | None:
        def weight_of(ins: Insight) -> float:
            if ins.weight is not None:
                return ins.weight
            return 1.0 if ins.confidence is None else ins.confidence

        net = _net_scores(insights, weight_of)
        if not self.allow_short:
            net = {s: v for s, v in net.items() if v > 0}
        total = math.fsum(abs(v) for v in net.values())
        if total <= 0:
            return {}
        return _clip_weights(
            {s: self.gross * v / total for s, v in sorted(net.items())}, self.max_weight
        )


def _covariance(
    ctx: Context, symbols: Sequence[str], lookback: int, method: str, min_obs: int
) -> list[list[float]] | None:
    """Covariance of the last ``lookback`` simple returns, or ``None`` without ``min_obs``."""
    from vietquant.portfolio.covariance import returns_from_prices
    from vietquant.portfolio.estimators import estimate_covariance_ext

    closes = [_closes(ctx, s, lookback + 1) for s in symbols]
    length = min(len(c) for c in closes)
    if length - 1 < min_obs:
        return None
    rows = returns_from_prices([[c[len(c) - length + t] for c in closes] for t in range(length)])
    if len(symbols) == 1:
        method = "sample"
    return estimate_covariance_ext(rows, method)


def _check_covariance(name: object) -> None:
    from vietquant.portfolio.estimators import covariance_estimators

    if name not in covariance_estimators:
        if isinstance(name, str):
            covariance_estimators.require_enabled(name)
        raise ValueError(f"covariance must be one of: {', '.join(covariance_estimators.names())}")


def _mv_universe(
    insights: Sequence[Insight], default_magnitude: float | None
) -> tuple[list[str], dict[str, float]]:
    """Symbols with a non-flat insight and their per-step expected return ``mu``."""
    mu: dict[str, float] = {}
    for ins in insights:
        if ins.direction == Direction.FLAT:
            continue
        step = ins.per_step
        if step is None:
            if default_magnitude is None:
                raise ValueError(
                    f"insight for {ins.symbol} has no magnitude: set one or default_magnitude"
                )
            step = int(ins.direction) * default_magnitude / (ins.horizon or 1)
        mu[ins.symbol] = mu.get(ins.symbol, 0.0) + step
    return sorted(mu), mu


def _constraints(gross: float, max_weight: float, allow_short: bool, n: int) -> Any:
    from vietquant.portfolio.optimize import Constraints

    if not allow_short:
        return Constraints(long_only=True, upper=max_weight, budget=gross, cash=True)
    return Constraints(
        long_only=False,
        lower=-max_weight,
        upper=max_weight,
        net_bounds=(-gross, gross),
        max_gross=gross,
    )


@dataclass(frozen=True, slots=True)
class MeanVariance(PortfolioConstructionModel):
    """Mean-variance weights ``max mu'w - risk_aversion/2 w'Sigma w`` from
    :func:`vietquant.portfolio.mean_variance`.  ``mu`` is ``direction * magnitude / period`` of
    the insights (their per-step expected return; insights without a magnitude use
    ``default_magnitude`` or raise); ``Sigma`` is the ``covariance`` estimate
    (``sample``/``ewma``/``ledoit_wolf``) of the last ``lookback`` returns.  Long-only keeps
    ``sum w <= gross`` (cash is the rest); with ``allow_short`` the net is within ``+-gross`` and
    ``sum |w| <= gross``.  ``None`` until ``min_obs`` returns exist."""

    lookback: int = 60
    risk_aversion: float = 3.0
    gross: float = 1.0
    max_weight: float = 1.0
    allow_short: bool = False
    covariance: str = "ledoit_wolf"
    default_magnitude: float | None = None
    min_obs: int = 10
    name: ClassVar[str] = "mean_variance"

    def __post_init__(self) -> None:
        _pos_int(self.lookback, "lookback")
        _pos_int(self.min_obs, "min_obs")
        _finite(self.risk_aversion, "risk_aversion", low=1e-12)
        _check_pcm(self.gross, self.max_weight)
        if self.default_magnitude is not None:
            _finite(self.default_magnitude, "default_magnitude", low=0.0)
        _check_covariance(self.covariance)

    def solve(
        self, symbols: Sequence[str], mu: Sequence[float], cov: Sequence[Sequence[float]]
    ) -> dict[str, float]:
        """The optimiser step alone (``mu`` per step, ``cov`` per step)."""
        from vietquant.portfolio.optimize import mean_variance

        alloc = mean_variance(
            cov,
            mu,
            risk_aversion=self.risk_aversion,
            constraints=_constraints(self.gross, self.max_weight, self.allow_short, len(symbols)),
            names=list(symbols),
        )
        return {s: w for s, w in alloc.as_dict().items() if abs(w) > 1e-12}

    def targets(self, ctx: Context, insights: Sequence[Insight]) -> dict[str, float] | None:
        symbols, mu = _mv_universe(insights, self.default_magnitude)
        if not symbols:
            return {}
        cov = _covariance(ctx, symbols, self.lookback, self.covariance, self.min_obs)
        if cov is None:
            return None
        return self.solve(symbols, [mu[s] for s in symbols], cov)


@dataclass(frozen=True, slots=True)
class BlackLitterman(PortfolioConstructionModel):
    """Black-Litterman weights from insights.

    The prior is the equilibrium ``pi = delta Sigma w_mkt`` with ``delta = risk_aversion`` and
    ``w_mkt`` the ``market_weights`` mapping (default equal weights over the symbols with an
    insight, renormalised).  Each non-flat insight is an absolute view ``mu_i = direction *
    magnitude / period`` with variance ``(1 - c) / c * tau * Sigma_ii`` (``c`` = confidence,
    default 0.5, which is the He-Litterman default ``omega = diag(P tau Sigma P')``;
    confidence is clipped to ``[0.01, 0.99]``).  The weights are the mean-variance solution
    (``risk_aversion = delta``) on the posterior mean and, with ``posterior_covariance``, the
    predictive covariance.  Constraints and covariance as in :class:`MeanVariance`."""

    lookback: int = 60
    risk_aversion: float = 2.5
    tau: float = 0.05
    gross: float = 1.0
    max_weight: float = 1.0
    allow_short: bool = False
    covariance: str = "ledoit_wolf"
    market_weights: Mapping[str, float] | None = None
    default_magnitude: float | None = None
    posterior_covariance: bool = False
    min_obs: int = 10
    name: ClassVar[str] = "black_litterman"

    def __post_init__(self) -> None:
        _pos_int(self.lookback, "lookback")
        _pos_int(self.min_obs, "min_obs")
        _finite(self.risk_aversion, "risk_aversion", low=1e-12)
        _finite(self.tau, "tau", low=1e-12)
        _check_pcm(self.gross, self.max_weight)
        if self.default_magnitude is not None:
            _finite(self.default_magnitude, "default_magnitude", low=0.0)
        _check_covariance(self.covariance)
        if self.market_weights is not None:
            for s, w in self.market_weights.items():
                _finite(w, f"market_weights[{s!r}]", low=0.0)

    def posterior(
        self,
        symbols: Sequence[str],
        views: Sequence[tuple[str, float, float | None]],
        cov: Sequence[Sequence[float]],
    ) -> Any:
        """The Black-Litterman posterior for ``views`` = ``(symbol, mu, confidence)``."""
        from vietquant.portfolio.optimize import black_litterman

        n = len(symbols)
        index = {s: i for i, s in enumerate(symbols)}
        if self.market_weights is None:
            w_mkt = [1.0 / n] * n
        else:
            raw = [float(self.market_weights.get(s, 0.0)) for s in symbols]
            total = math.fsum(raw)
            if total <= 0:
                raise ValueError("market_weights must give the universe a positive weight")
            w_mkt = [v / total for v in raw]
        p = [[1.0 if j == index[s] else 0.0 for j in range(n)] for s, _, _ in views]
        q = [mu for _, mu, _ in views]
        omega = []
        for s, _, conf in views:
            c = 0.5 if conf is None else min(0.99, max(0.01, conf))
            omega.append((1.0 - c) / c * self.tau * cov[index[s]][index[s]])
        return black_litterman(
            cov,
            w_mkt,
            risk_aversion=self.risk_aversion,
            tau=self.tau,
            views_p=p,
            views_q=q,
            omega=omega,
        )

    def targets(self, ctx: Context, insights: Sequence[Insight]) -> dict[str, float] | None:
        from vietquant.portfolio.optimize import mean_variance

        symbols, _ = _mv_universe(insights, self.default_magnitude)
        if not symbols:
            return {}
        cov = _covariance(ctx, symbols, self.lookback, self.covariance, self.min_obs)
        if cov is None:
            return None
        views = []
        for ins in insights:
            if ins.direction == Direction.FLAT:
                continue
            step = ins.per_step
            if step is None:
                assert self.default_magnitude is not None  # _mv_universe raised otherwise
                step = int(ins.direction) * self.default_magnitude / (ins.horizon or 1)
            views.append((ins.symbol, step, ins.confidence))
        post = self.posterior(symbols, views, cov)
        alloc = mean_variance(
            post.cov if self.posterior_covariance else cov,
            post.mu,
            risk_aversion=self.risk_aversion,
            constraints=_constraints(self.gross, self.max_weight, self.allow_short, len(symbols)),
            names=list(symbols),
        )
        return {s: w for s, w in alloc.as_dict().items() if abs(w) > 1e-12}


# -- risk management -------------------------------------------------------------------------


class RiskManagementModel(ABC):
    """Adjusts the target weights before execution; called every step with the current targets
    (a risk model may also liquidate a held symbol by returning weight 0 for it).  ``reset`` runs
    at the start of each run."""

    name: ClassVar[str] = "risk"

    def reset(self) -> None:  # noqa: B027
        """Forget per-run state."""

    @abstractmethod
    def manage(self, ctx: Context, targets: dict[str, float], step: int) -> dict[str, float]: ...


@dataclass(slots=True)
class MaxDrawdownPerSecurity(RiskManagementModel):
    """Liquidate a position whose loss against its average entry price reaches ``max_drawdown``
    (0.1 = 10%), at the closing price.  The symbol stays at weight 0 for ``cooldown`` steps."""

    max_drawdown: float = 0.1
    cooldown: int = 0
    name: ClassVar[str] = "max_drawdown"
    _blocked: dict[str, int] = field(default_factory=dict, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _finite(self.max_drawdown, "max_drawdown", low=1e-12, high=1.0)
        if (
            isinstance(self.cooldown, bool)
            or not isinstance(self.cooldown, int)
            or self.cooldown < 0
        ):
            raise ValueError("cooldown must be a nonnegative integer")

    def reset(self) -> None:
        self._blocked.clear()

    def manage(self, ctx: Context, targets: dict[str, float], step: int) -> dict[str, float]:
        out = dict(targets)
        for position in ctx.portfolio.positions:
            symbol = position.symbol
            price = ctx.price(symbol)
            if price is None or position.quantity == 0 or position.avg_price <= 0:
                continue
            sign = 1 if position.quantity > 0 else -1
            loss = sign * (float(position.avg_price) - float(price)) / float(position.avg_price)
            if loss >= self.max_drawdown:
                self._blocked[symbol] = step + self.cooldown
        for symbol, until in list(self._blocked.items()):
            if step <= until:
                out[symbol] = 0.0
            else:
                del self._blocked[symbol]
        return out


@dataclass(slots=True)
class TrailingStop(RiskManagementModel):
    """Liquidate a position when the close falls ``trail`` (a fraction) below the highest close
    since it was first seen held (shorts: rises above the lowest close).  The stop is checked
    on closes; it is not an intrabar stop order (use ``Context.trailing_stop`` for that).  The
    symbol stays at weight 0 for ``cooldown`` steps."""

    trail: float = 0.1
    cooldown: int = 0
    name: ClassVar[str] = "trailing_stop"
    _extreme: dict[str, float] = field(default_factory=dict, init=False, repr=False, compare=False)
    _blocked: dict[str, int] = field(default_factory=dict, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _finite(self.trail, "trail", low=1e-12, high=1.0)
        if (
            isinstance(self.cooldown, bool)
            or not isinstance(self.cooldown, int)
            or self.cooldown < 0
        ):
            raise ValueError("cooldown must be a nonnegative integer")

    def reset(self) -> None:
        self._extreme.clear()
        self._blocked.clear()

    def manage(self, ctx: Context, targets: dict[str, float], step: int) -> dict[str, float]:
        out = dict(targets)
        held = {p.symbol: p for p in ctx.portfolio.positions if p.quantity != 0}
        for symbol in list(self._extreme):
            if symbol not in held:
                del self._extreme[symbol]
        for symbol, position in held.items():
            price = ctx.price(symbol)
            if price is None:
                continue
            px = float(price)
            long = position.quantity > 0
            best = self._extreme.get(symbol, px)
            best = max(best, px) if long else min(best, px)
            self._extreme[symbol] = best
            hit = px <= best * (1.0 - self.trail) if long else px >= best * (1.0 + self.trail)
            if hit:
                self._blocked[symbol] = step + self.cooldown
        for symbol, until in list(self._blocked.items()):
            if step <= until:
                out[symbol] = 0.0
            else:
                del self._blocked[symbol]
        return out


@dataclass(frozen=True, slots=True)
class SectorExposureCap(RiskManagementModel):
    """Cap the gross exposure ``sum |w|`` of each sector at ``max_exposure``: the weights of an
    over-limit sector are scaled down proportionally (the excess stays in cash).
    ``sectors`` maps a sector name to its symbols; unlisted symbols are not capped."""

    sectors: Mapping[str, Sequence[str]] = field(default_factory=dict)
    max_exposure: float = 0.3
    name: ClassVar[str] = "sector_cap"

    def __post_init__(self) -> None:
        _finite(self.max_exposure, "max_exposure", low=0.0)
        seen: dict[str, str] = {}
        for sector, symbols in self.sectors.items():
            for s in symbols:
                if s in seen:
                    raise ValueError(f"symbol {s} is in sectors {seen[s]} and {sector}")
                seen[s] = sector

    def manage(self, ctx: Context, targets: dict[str, float], step: int) -> dict[str, float]:
        out = dict(targets)
        for symbols in self.sectors.values():
            gross = math.fsum(abs(out.get(s, 0.0)) for s in symbols)
            if gross > self.max_exposure:
                scale = self.max_exposure / gross
                for s in symbols:
                    if s in out:
                        out[s] *= scale
        return out


# -- execution -------------------------------------------------------------------------------


class ExecutionModel:
    """How target weights reach the market.  ``algo`` is an execution algorithm of
    ``backtest/algos.py`` that works each order as child orders (``None``: send the order at
    once); ``execute`` places the orders for the symbols whose target changed."""

    name: ClassVar[str] = "execution"

    @property
    def algo(self) -> ExecAlgo | None:
        return None

    def execute(self, ctx: Context, targets: Mapping[str, float], changed: Sequence[str]) -> None:
        for symbol in changed:
            ctx.order_target_percent(symbol, targets.get(symbol, 0.0))


@dataclass(frozen=True, slots=True)
class ImmediateExecution(ExecutionModel):
    """One market order per changed symbol, filled by the engine at the next bar."""

    name: ClassVar[str] = "immediate"


@dataclass(frozen=True, slots=True)
class VwapExecution(ExecutionModel):
    """Work each order along a volume profile (:class:`~vietquant.backtest.algos.Vwap`): the
    historical profile over ``horizon`` steps, or explicit ``profile`` weights."""

    horizon: int = 5
    profile: Sequence[float] | str = "historical"
    lookback: int = 5
    name: ClassVar[str] = "vwap"

    def __post_init__(self) -> None:
        self._algo()  # validate

    def _algo(self) -> Vwap:
        horizon = None if not isinstance(self.profile, str) else self.horizon
        return Vwap(self.profile, horizon, None, self.lookback)

    @property
    def algo(self) -> ExecAlgo:
        return self._algo()


@dataclass(frozen=True, slots=True)
class PovExecution(ExecutionModel):
    """Work each order at ``rate`` of the volume of the bar that just closed
    (:class:`~vietquant.backtest.algos.Pov`)."""

    rate: float = 0.1
    name: ClassVar[str] = "pov"

    def __post_init__(self) -> None:
        self._algo()

    def _algo(self) -> Pov:
        return Pov(Decimal(str(self.rate)))

    @property
    def algo(self) -> ExecAlgo:
        return self._algo()


@dataclass(frozen=True, slots=True)
class SpreadGatedExecution(ExecutionModel):
    """Send (or work, with ``inner``) orders only while the estimated spread is at most
    ``max_spread_bps`` (:class:`~vietquant.backtest.algos.SpreadGated`: Corwin-Schultz high-low
    estimate).  After ``max_wait`` closed bars the gate opens once.  Without ``inner`` the
    order is sent whole when the gate opens."""

    max_spread_bps: float = 50.0
    max_wait: int | None = None
    inner: Any = None
    name: ClassVar[str] = "spread_gated"

    def __post_init__(self) -> None:
        if self.inner is not None:
            object.__setattr__(
                self, "inner", _build("execution", EXECUTIONS, ExecutionModel, self.inner)
            )
        self._algo()

    def _algo(self) -> SpreadGated:
        inner = None if self.inner is None else self.inner.algo
        return SpreadGated(inner or Twap(slices=1), self.max_spread_bps, self.max_wait)

    @property
    def algo(self) -> ExecAlgo:
        return self._algo()


ALPHAS: dict[str, type[AlphaModel]] = {
    c.name: c for c in (MomentumAlpha, EmaCrossAlpha, MeanReversionAlpha, CompositeAlpha)
}
PORTFOLIOS: dict[str, type[PortfolioConstructionModel]] = {
    c.name: c for c in (EqualWeighting, InsightWeighting, MeanVariance, BlackLitterman)
}
RISKS: dict[str, type[RiskManagementModel]] = {
    c.name: c for c in (MaxDrawdownPerSecurity, TrailingStop, SectorExposureCap)
}
EXECUTIONS: dict[str, type[ExecutionModel]] = {
    c.name: c for c in (ImmediateExecution, VwapExecution, PovExecution, SpreadGatedExecution)
}


def _build(kind: str, registry: Mapping[str, type[_T]], base: type[_T], spec: object) -> _T:
    """An instance of ``base`` from an instance, a registry name or ``{"name": ..., **params}``."""
    if isinstance(spec, base):
        return spec
    params: dict[str, object] = {}
    if isinstance(spec, str):
        name = spec
    elif isinstance(spec, Mapping) and "name" in spec:
        name = str(spec["name"])
        params = {k: v for k, v in spec.items() if k != "name"}
    else:
        raise ValueError(f"{kind} must be a {base.__name__}, a name or a mapping with a 'name'")
    try:
        cls = registry[name]
    except KeyError:
        raise ValueError(f"unknown {kind} {name!r}; choose from {sorted(registry)}") from None
    try:
        return cls(**params)  # type: ignore[call-arg]
    except TypeError as exc:
        raise ValueError(f"invalid parameters for {kind} {name}: {exc}") from None


def _plain(value: object) -> object:
    if hasattr(value, "name") and not isinstance(value, str | Mapping | list | tuple):
        return spec_of(value)
    if isinstance(value, Mapping):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    if isinstance(value, Decimal):
        return str(value)
    return value


def spec_of(component: object) -> dict[str, object]:
    """JSON-safe ``{"name": ..., **params}`` of a framework component (the inverse of the lab
    form); only the parameters that are dataclass fields are listed."""
    out: dict[str, object] = {"name": getattr(component, "name", type(component).__name__)}
    if dataclasses.is_dataclass(component):
        for f in dataclasses.fields(component):
            if f.init:
                out[f.name] = _plain(getattr(component, f.name))
    return out


# -- the strategy ----------------------------------------------------------------------------


class _Core(Strategy):
    """The framework loop (alpha, insight bookkeeping, portfolio construction, risk, orders)."""

    name = "framework_core"

    def __init__(
        self,
        alpha: AlphaModel,
        portfolio: PortfolioConstructionModel,
        risks: tuple[RiskManagementModel, ...],
        execution: ExecutionModel,
        symbols: tuple[str, ...] | None,
        alpha_every: int,
        rebalance_every: int,
        flat_tolerance: float,
        min_change: float,
    ) -> None:
        super().__init__()
        self.alpha, self.pcm, self.risks, self.execution = alpha, portfolio, risks, execution
        self.universe = symbols
        self.alpha_every, self.rebalance_every = alpha_every, rebalance_every
        self.flat_tolerance, self.min_change = flat_tolerance, min_change
        self.algo_wrapper: AlgoStrategy | None = None
        self._reset()

    def _reset(self) -> None:
        self.step = 0
        self.pending: list[Insight] = []  # unexpired, for scoring
        self.scores: list[InsightScore] = []
        self.generated = 0
        self.desired: dict[str, float] = {}
        self.executed: dict[str, float] = {}
        self.history: list[tuple[int, dict[str, float]]] = []  # (ts_ns, adjusted targets)
        self._hits = 0
        self._abs_error_sum = 0.0
        self._error_n = 0

    def on_start(self, ctx: Context) -> None:
        self._reset()
        for risk in self.risks:
            risk.reset()

    # insights ------------------------------------------------------------------------------

    def _expired(self, ins: Insight, ctx: Context) -> bool:
        assert ins.generated_step is not None and ins.generated_ns is not None
        if isinstance(ins.period, timedelta):
            return (
                ctx.ts_ns >= ins.generated_ns + int(ins.period / timedelta(microseconds=1)) * 1000
            )
        return self.step >= ins.generated_step + ins.period

    def _score(self, ctx: Context) -> None:
        still: list[Insight] = []
        scored = False
        for ins in self.pending:
            if not self._expired(ins, ctx):
                still.append(ins)
                continue
            exit_price = ctx.price(ins.symbol)
            if exit_price is None or ins.price is None:
                continue
            realized = float(exit_price / ins.price) - 1.0
            direction = int(ins.direction)
            hit = (
                abs(realized) <= self.flat_tolerance if direction == 0 else direction * realized > 0
            )
            error = None if ins.magnitude is None else realized - direction * ins.magnitude
            assert ins.generated_ns is not None
            self.scores.append(
                InsightScore(
                    ins.symbol,
                    ins.source,
                    direction,
                    ins.magnitude,
                    ins.confidence,
                    ins.generated_ns,
                    ctx.ts_ns,
                    ins.price,
                    exit_price,
                    realized,
                    hit,
                    error,
                )
            )
            self._hits += hit
            if error is not None:
                self._error_n += 1
                self._abs_error_sum += abs(error)
            scored = True
        self.pending = still
        if scored:
            values = {"insight_hit_rate": self._hits / len(self.scores)}
            if self._error_n:
                values["insight_abs_error"] = self._abs_error_sum / self._error_n
            ctx.record(**values)

    def active(self) -> list[Insight]:
        """The latest unexpired insight of each ``(symbol, source)``."""
        latest: dict[tuple[str, str], Insight] = {}
        for ins in self.pending:  # generation order: later overrides earlier
            latest[(ins.symbol, ins.source)] = ins
        return [latest[k] for k in sorted(latest)]

    def _generate(self, ctx: Context, symbols: Sequence[str]) -> None:
        for ins in self.alpha.update(ctx, symbols):
            if not isinstance(ins, Insight):
                raise ValueError("an alpha model must return Insight objects")
            price = ctx.price(ins.symbol)
            if price is None:
                continue
            self.pending.append(
                dataclasses.replace(
                    ins, generated_ns=ctx.ts_ns, generated_step=self.step, price=price
                )
            )
            self.generated += 1

    # the loop ------------------------------------------------------------------------------

    def on_bar(self, ctx: Context) -> None:
        self.step += 1
        symbols = tuple(s for s in (self.universe or ctx.symbols) if ctx.price(s) is not None)
        self._score(ctx)
        if (self.step - 1) % self.alpha_every == 0:
            self._generate(ctx, symbols)
        if (self.step - 1) % self.rebalance_every == 0:
            targets = self.pcm.targets(ctx, self.active())
            if targets is not None:
                unknown = sorted(set(targets) - set(ctx.symbols))
                if unknown:
                    raise ValueError(f"portfolio model targeted unknown symbols: {unknown}")
                self.desired = dict(targets)
        adjusted = dict(self.desired)
        for risk in self.risks:
            adjusted = risk.manage(ctx, adjusted, self.step)
        changed = sorted(
            s
            for s in set(adjusted) | set(self.executed)
            if abs(adjusted.get(s, 0.0) - self.executed.get(s, 0.0)) > self.min_change
        )
        if not changed:
            return
        self.history.append((ctx.ts_ns, dict(adjusted)))
        if self.algo_wrapper is not None:  # a changed target replaces the order being worked
            for pid, parent in list(self.algo_wrapper.parents.items()):
                if parent.status == "working" and parent.symbol in changed:
                    ctx.cancel(pid)
        self.execution.execute(ctx, adjusted, changed)
        self.executed = {s: w for s, w in adjusted.items() if w != 0.0}


class FrameworkStrategy(Strategy):
    """Compose ``alpha``, ``portfolio``, ``risk`` and ``execution`` into one strategy.

    Each component is an instance, a registry name (defaults) or ``{"name": ..., **params}``;
    ``risk`` is one component, a list of them (applied in order) or ``None``; ``execution``
    defaults to :class:`ImmediateExecution`.  ``symbols`` limits the universe, the alpha runs every
    ``alpha_every`` steps and the targets are rebuilt every ``rebalance_every`` steps (orders go out
    when an adjusted target moves by more than ``min_change``; 0 means any change).  A flat insight
    counts as a hit when ``|realized| <= flat_tolerance``.  ``algo_options`` (``max_child_qty``,
    ``min_quantity``, ``band``; decimals as strings) is passed to the ``AlgoStrategy`` that works
    the orders when the execution model has an algorithm.

    Results: ``scores()`` (one :class:`InsightScore` per expired insight), ``summary()``,
    ``active_insights()``, ``targets_log()`` and the recorded series ``insight_hit_rate`` and
    ``insight_abs_error``.  Insights still open at the end of the run are not scored.
    """

    name = "framework"

    def __init__(
        self,
        alpha: object,
        portfolio: object = "equal",
        risk: object = None,
        execution: object = "immediate",
        symbols: Sequence[str] | None = None,
        alpha_every: int = 1,
        rebalance_every: int = 1,
        flat_tolerance: float = 0.0,
        min_change: float = 0.0,
        algo_options: Mapping[str, object] | None = None,
    ) -> None:
        alpha_m = _build("alpha", ALPHAS, AlphaModel, alpha)
        pcm = _build("portfolio", PORTFOLIOS, PortfolioConstructionModel, portfolio)
        raw_risks = [] if risk is None else risk if isinstance(risk, list | tuple) else [risk]
        risks = tuple(_build("risk", RISKS, RiskManagementModel, r) for r in raw_risks)
        exe = _build("execution", EXECUTIONS, ExecutionModel, execution)
        _pos_int(alpha_every, "alpha_every")
        _pos_int(rebalance_every, "rebalance_every")
        _finite(flat_tolerance, "flat_tolerance", low=0.0)
        _finite(min_change, "min_change", low=0.0)
        options = dict(algo_options or {})
        unknown = sorted(set(options) - {"max_child_qty", "min_quantity", "band"})
        if unknown:
            raise ValueError(f"unknown algo_options: {unknown}")
        super().__init__(
            alpha=spec_of(alpha_m),
            portfolio=spec_of(pcm),
            risk=[spec_of(r) for r in risks],
            execution=spec_of(exe),
            symbols=None if symbols is None else list(symbols),
            alpha_every=alpha_every,
            rebalance_every=rebalance_every,
            flat_tolerance=flat_tolerance,
            min_change=min_change,
            algo_options=options,
        )
        self.alpha, self.portfolio, self.risks, self.execution = alpha_m, pcm, risks, exe
        self.core = _Core(
            alpha_m,
            pcm,
            risks,
            exe,
            None if symbols is None else tuple(symbols),
            alpha_every,
            rebalance_every,
            flat_tolerance,
            min_change,
        )
        algo = exe.algo
        inner: Strategy = self.core
        if algo is not None:
            kwargs: dict[str, Any] = {}
            if "max_child_qty" in options:
                kwargs["max_child_qty"] = Decimal(str(options["max_child_qty"]))
            if "min_quantity" in options:
                kwargs["min_quantity"] = Decimal(str(options["min_quantity"]))
            if "band" in options:
                kwargs["band"] = Decimal(str(options["band"]))
            wrapper = AlgoStrategy(self.core, algo, **kwargs)
            self.core.algo_wrapper = wrapper
            inner = wrapper
        self.inner = inner

    def on_start(self, ctx: Context) -> None:
        self.inner.on_start(ctx)

    def on_bar(self, ctx: Context) -> None:
        self.inner.on_bar(ctx)

    def on_fill(self, ctx: Context, fill: Fill) -> None:
        self.inner.on_fill(ctx, fill)

    def on_end(self, ctx: Context) -> None:
        self.inner.on_end(ctx)

    # results -------------------------------------------------------------------------------

    def scores(self) -> list[InsightScore]:
        """Scores of the insights that expired during the run."""
        return list(self.core.scores)

    def summary(self) -> dict[str, Any]:
        """:func:`summarize_insights` of :meth:`scores` plus ``generated`` and ``open`` counts."""
        out = summarize_insights(self.core.scores)
        out["generated"] = self.core.generated
        out["open"] = len(self.core.pending)
        return out

    def active_insights(self) -> list[Insight]:
        """The insights portfolio construction would see now."""
        return self.core.active()

    def targets_log(self) -> list[tuple[int, dict[str, float]]]:
        """``(timestamp, adjusted targets)`` each time the targets changed."""
        return [(ts, dict(w)) for ts, w in self.core.history]
