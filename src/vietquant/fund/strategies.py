"""Hedge-fund engine strategies built on :mod:`vietquant.fund.signals`.

Each strategy computes the same causal weights as the matching pure function in
:mod:`vietquant.fund.signals`, from the close-to-close returns of every symbol through the
current bar, and moves to them with :meth:`Context.rebalance`.  Targets are equity fractions, so
futures multipliers, lots and contract sizes are handled by the engine.  Orders fill at the open
of the next bar (the engine's convention).  That equals the close-to-close timing of
:func:`vietquant.fund.signals.backtest_weights` (weights decided at the close of ``t`` earn the
return of ``t + 1``) **only when each open equals the previous close**; on real bars the engine
earns open-to-close of ``t + 1`` and misses the overnight gap between the decision close and the
next open, so the two P&L series differ by that gap (plus lot rounding and costs).

Bars must be synchronous across symbols (forward-fill gaps before the run, as for
``OptimizedPortfolio``); series are right-aligned and symbols that start late carry ``None``
returns.  Every rebalance recomputes the signals over the whole history (O(T) per symbol), so
keep ``rebalance_every`` at its monthly default for long runs.  Sources are listed in
:mod:`vietquant.fund.signals` and, for the crash guard, residual momentum and the value-momentum
and multi-factor blends, in :mod:`vietquant.fund.momentum`.  Declared single-currency: all
instruments must be quoted in the account currency.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from typing import Literal

from vietquant.backtest.strategy import Context, Strategy
from vietquant.fund.momentum import (
    BLEND_SCALES,
    dynamic_momentum_scale,
    dynamic_momentum_weights,
    momentum_scores,
    multi_factor_blend,
    residual_momentum_scores,
    residual_momentum_weights,
)
from vietquant.fund.signals import (
    Weights,
    carry_weights,
    cross_sectional_momentum,
    rolling_risk_parity,
    trend_weights,
    tsmom_weights,
    value_scores,
)

__all__ = [
    "BLEND_SIGNALS",
    "CarryStrategy",
    "CrossSectionalMomentumLS",
    "MultiFactorBlend",
    "ResidualMomentumLS",
    "RiskParityVolTarget",
    "TimeSeriesMomentum",
    "TrendFollowing",
    "ValueMomentumLS",
]

BLEND_SIGNALS = ("momentum", "residual_momentum", "value")


def _int(value: object, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _pos(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a positive finite number")
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


class _FundStrategy(Strategy):
    """Shared scheduling: recompute and rebalance on every ``rebalance_every``-th bar."""

    def __init__(self, rebalance_every: int, **params: object) -> None:
        _int(rebalance_every, "rebalance_every")
        super().__init__(rebalance_every=rebalance_every, **params)
        self._every = rebalance_every
        self._bar = 0

    def on_start(self, ctx: Context) -> None:
        self._bar = 0

    def on_bar(self, ctx: Context) -> None:
        due = self._bar % self._every == 0
        self._bar += 1
        if not due:
            return
        columns: dict[str, list[float]] = {}
        for symbol in ctx.symbols:
            closes, hi = ctx.view(symbol)
            columns[symbol] = [float(c) for c in closes[:hi]]
        length = max((len(c) for c in columns.values()), default=0)
        panel: dict[str, list[float | None]] = {}
        for symbol, closes in columns.items():
            returns = [closes[i] / closes[i - 1] - 1.0 for i in range(1, len(closes))]
            panel[symbol] = [None] * (length - len(returns)) + returns
        if not length:
            return
        weights = self._weights(ctx, panel)
        ctx.rebalance(weights)

    def _weights(self, ctx: Context, panel: dict[str, list[float | None]]) -> Weights:
        """Target equity fractions for the current bar (``{}`` = flat)."""
        raise NotImplementedError


class TimeSeriesMomentum(_FundStrategy):
    """Time-series momentum: sign of the 12-month return at a 40% vol target per instrument."""

    name = "tsmom"

    def __init__(
        self,
        lookback: int = 252,
        vol_target: float = 0.40,
        center_of_mass: float = 60.0,
        annualisation: float = 261.0,
        max_leverage: float | None = None,
        rebalance_every: int = 21,
    ) -> None:
        _int(lookback, "lookback")
        _pos(vol_target, "vol_target")
        _pos(center_of_mass, "center_of_mass")
        _pos(annualisation, "annualisation")
        if max_leverage is not None:
            _pos(max_leverage, "max_leverage")
        super().__init__(
            rebalance_every,
            lookback=lookback,
            vol_target=vol_target,
            center_of_mass=center_of_mass,
            annualisation=annualisation,
            max_leverage=max_leverage,
        )
        self._kw = (lookback, vol_target, center_of_mass, annualisation, 20, max_leverage)

    def _weights(self, ctx: Context, panel: dict[str, list[float | None]]) -> Weights:
        return tsmom_weights(panel, *self._kw)[-1]


class TrendFollowing(_FundStrategy):
    """Multi-lookback (1/3/12-month) trend following at a 10% portfolio vol target (HOP)."""

    name = "trend_following"

    def __init__(
        self,
        lookbacks: Sequence[int] = (21, 63, 252),
        vol_target: float = 0.10,
        center_of_mass: float = 60.0,
        annualisation: float = 261.0,
        max_leverage: float | None = None,
        target: Literal["portfolio", "instrument"] = "portfolio",
        rebalance_every: int = 21,
    ) -> None:
        looks = tuple(lookbacks)
        if not looks:
            raise ValueError("lookbacks must not be empty")
        for k in looks:
            _int(k, "lookbacks")
        if target not in ("portfolio", "instrument"):
            raise ValueError("target must be 'portfolio' or 'instrument'")
        _pos(vol_target, "vol_target")
        _pos(center_of_mass, "center_of_mass")
        _pos(annualisation, "annualisation")
        if max_leverage is not None:
            _pos(max_leverage, "max_leverage")
        super().__init__(
            rebalance_every,
            lookbacks=looks,
            vol_target=vol_target,
            center_of_mass=center_of_mass,
            annualisation=annualisation,
            max_leverage=max_leverage,
            target=target,
        )
        self._kw = (looks, vol_target, center_of_mass, annualisation, 20, max_leverage, target)

    def _weights(self, ctx: Context, panel: dict[str, list[float | None]]) -> Weights:
        return trend_weights(panel, *self._kw)[-1]


def _symbols(value: object, name: str) -> tuple[str, ...]:
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise ValueError(f"{name} must be a list of symbols")
    out = tuple(value)
    if any(not isinstance(s, str) or not s for s in out) or len(set(out)) != len(out):
        raise ValueError(f"{name} must hold distinct non-empty symbols")
    return out


def _split(
    panel: dict[str, list[float | None]], aside: Sequence[str]
) -> tuple[dict[str, list[float | None]], dict[str, list[float | None]]]:
    """Ranked panel and the symbols kept aside as market or factor series."""
    missing = [s for s in aside if s not in panel]
    if missing:
        raise ValueError(f"symbols {missing} are not in the run's universe")
    ranked = {s: v for s, v in panel.items() if s not in aside}
    if not ranked:
        raise ValueError("no symbols left to rank after removing the market and factor symbols")
    return ranked, {s: panel[s] for s in aside}


class CrossSectionalMomentumLS(_FundStrategy):
    """Dollar-neutral 12-1 cross-sectional momentum with rank-centred weights."""

    name = "xs_momentum_ls"

    def __init__(
        self,
        lookback: int = 252,
        skip: int = 21,
        gross: float = 1.0,
        rebalance_every: int = 21,
        crash_guard: bool | Mapping[str, object] = False,
        market_symbol: str | None = None,
    ) -> None:
        """``crash_guard`` (off by default) scales the book by the Daniel-Moskowitz (2016) dynamic
        momentum weight (:func:`~vietquant.fund.momentum.dynamic_momentum_weights`): ``True``
        uses the defaults, a mapping overrides ``bear_window``, ``variance_window``,
        ``wml_variance_window``, ``vol_target``, ``annualisation``, ``min_periods``,
        ``min_scale`` or ``max_scale``. The book is flat until the forecast exists (about
        ``max(bear_window, lookback) + 2 * min_periods`` bars) and its volatility is then
        ``vol_target`` whatever ``gross`` is. ``market_symbol`` names a bar series (for example
        an index) used as the market return and left out of the ranking; by default the market
        is the equal-weighted mean of the ranked symbols.
        """
        _int(lookback, "lookback")
        _int(skip, "skip", 0)
        if skip >= lookback:
            raise ValueError("skip must be smaller than lookback")
        _pos(gross, "gross")
        guard: dict[str, object] | None
        if isinstance(crash_guard, bool):
            guard = {} if crash_guard else None
        elif isinstance(crash_guard, Mapping):
            guard = dict(crash_guard)
        else:
            raise ValueError("crash_guard must be a bool or a mapping of dynamic momentum options")
        if guard is not None:
            dynamic_momentum_scale([None, None], [None, None], **guard)  # type: ignore[arg-type]
        if market_symbol is not None:
            if guard is None:
                raise ValueError("market_symbol needs crash_guard")
            if not isinstance(market_symbol, str) or not market_symbol:
                raise ValueError("market_symbol must be a symbol name")
        extra: dict[str, object] = {}  # recorded only when set, so the default params are unchanged
        if guard is not None:
            extra["crash_guard"] = {k: _plain(v) for k, v in guard.items()}
        if market_symbol is not None:
            extra["market_symbol"] = market_symbol
        super().__init__(rebalance_every, lookback=lookback, skip=skip, gross=gross, **extra)
        self._kw = (lookback, skip, gross)
        self._guard, self._market = guard, market_symbol

    def _weights(self, ctx: Context, panel: dict[str, list[float | None]]) -> Weights:
        if self._guard is None:
            return cross_sectional_momentum(panel, *self._kw)[-1]
        ranked, aside = _split(panel, [self._market] if self._market else [])
        market = aside[self._market] if self._market else None
        lookback, skip, gross = self._kw
        return dynamic_momentum_weights(
            ranked,
            lookback,
            skip,
            gross,
            market,
            **self._guard,  # type: ignore[arg-type]
        )[-1]


class ResidualMomentumLS(_FundStrategy):
    """Dollar-neutral residual momentum (Blitz, Huij & Martens 2011), rank-centred weights."""

    name = "residual_momentum_ls"

    def __init__(
        self,
        window: int = 756,
        lookback: int = 252,
        skip: int = 21,
        gross: float = 1.0,
        factor_symbols: Sequence[str] | None = None,
        rebalance_every: int = 21,
    ) -> None:
        """Each symbol's returns are regressed on the factors over the last ``window`` bars; the
        score is the residual return over the 12-1 formation window divided by its standard
        deviation (:func:`~vietquant.fund.momentum.residual_momentum_scores`).
        ``factor_symbols`` names bar series (an index, size and value proxies) used as the
        factor returns and left out of the ranking; by default the one factor is the
        equal-weighted mean of the ranked symbols.
        """
        _int(window, "window", 3)
        _int(lookback, "lookback")
        _int(skip, "skip", 0)
        if lookback - skip < 3:
            raise ValueError("lookback - skip must be at least 3")
        if lookback > window:
            raise ValueError("window must be at least lookback")
        _pos(gross, "gross")
        factors = None if factor_symbols is None else _symbols(factor_symbols, "factor_symbols")
        if factors is not None and not factors:
            raise ValueError("factor_symbols must not be empty")
        super().__init__(
            rebalance_every,
            window=window,
            lookback=lookback,
            skip=skip,
            gross=gross,
            factor_symbols=None if factors is None else list(factors),
        )
        self._kw = (window, lookback, skip, gross)
        self._factors = factors

    def _weights(self, ctx: Context, panel: dict[str, list[float | None]]) -> Weights:
        window, lookback, skip, gross = self._kw
        ranked, aside = _split(panel, self._factors or ())
        tail = {
            s: v[-window:] for s, v in ranked.items()
        }  # the score at the last bar needs no more
        factors = {s: v[-window:] for s, v in aside.items()} if aside else None
        return residual_momentum_weights(tail, factors, window, lookback, skip, gross)[-1]


class MultiFactorBlend(_FundStrategy):
    """Rank-weighted blend of momentum, residual momentum and value signals (AMP 2013)."""

    name = "multi_factor_blend"

    def __init__(
        self,
        signals: Sequence[str] = ("value", "momentum"),
        coefficients: Mapping[str, float] | None = None,
        lookback: int = 252,
        skip: int = 21,
        window: int = 756,
        value_years: float = 5.0,
        periods_per_year: int = 252,
        factor_symbols: Sequence[str] | None = None,
        scale: Literal["none", "inverse_vol"] = "none",
        vol_target: float | None = None,
        max_leverage: float | None = None,
        gross: float = 1.0,
        rebalance_every: int = 21,
    ) -> None:
        """``signals`` picks from ``momentum`` (12-1), ``residual_momentum`` and ``value`` (the
        5-year measure); ``coefficients`` maps each to its weight (default equal). Every signal
        is turned into rank-centred weights and combined by
        :func:`~vietquant.fund.momentum.multi_factor_blend`; ``scale="inverse_vol"`` gives each
        component equal ex-ante risk, ``vol_target`` scales the book to an annualised volatility
        and ``max_leverage`` caps its gross exposure. The book is flat until every signal
        exists, which for ``value`` takes ``value_years`` plus half a year of bars.
        ``factor_symbols`` are the factor series of ``residual_momentum`` (left out of the
        ranking). Without ``scale`` and ``vol_target`` only the last ``max(lookback, window,
        value history)`` bars are used per rebalance; otherwise the whole history is, as the
        volatilities need it.
        """
        keys = _symbols(signals, "signals")
        if not keys or any(k not in BLEND_SIGNALS for k in keys):
            raise ValueError(f"signals must be a non-empty list drawn from {BLEND_SIGNALS}")
        if coefficients is not None and (
            not isinstance(coefficients, Mapping) or set(coefficients) != set(keys)
        ):
            raise ValueError("coefficients must name exactly the signals")
        if coefficients is not None:
            values = [coefficients[k] for k in keys]
            if any(isinstance(c, bool) or not isinstance(c, int | float) for c in values) or not (
                all(math.isfinite(c) for c in values) and any(values)
            ):
                raise ValueError("coefficients must be finite numbers, not all zero")
        _int(lookback, "lookback")
        _int(skip, "skip", 0)
        if skip >= lookback:
            raise ValueError("skip must be smaller than lookback")
        _int(window, "window", 3)
        if "residual_momentum" in keys and (lookback - skip < 3 or lookback > window):
            raise ValueError("residual_momentum needs lookback - skip >= 3 and window >= lookback")
        _pos(value_years, "value_years")
        _int(periods_per_year, "periods_per_year")
        factors = None if factor_symbols is None else _symbols(factor_symbols, "factor_symbols")
        if factors is not None and (not factors or "residual_momentum" not in keys):
            raise ValueError("factor_symbols needs residual_momentum and at least one symbol")
        if scale not in BLEND_SCALES:
            raise ValueError(f"scale must be one of {', '.join(BLEND_SCALES)}")
        if vol_target is not None:
            _pos(vol_target, "vol_target")
        if max_leverage is not None:
            _pos(max_leverage, "max_leverage")
        _pos(gross, "gross")
        super().__init__(
            rebalance_every,
            signals=list(keys),
            coefficients=None if coefficients is None else dict(coefficients),
            lookback=lookback,
            skip=skip,
            window=window,
            value_years=value_years,
            periods_per_year=periods_per_year,
            factor_symbols=None if factors is None else list(factors),
            scale=scale,
            vol_target=vol_target,
            max_leverage=max_leverage,
            gross=gross,
        )
        self._keys, self._coef, self._factors = keys, coefficients, factors
        self._look = (lookback, skip, window)
        self._value = (value_years, periods_per_year)
        self._blend = (gross, scale, vol_target, max_leverage)

    def _history(self) -> int | None:
        """Bars the last-date weights depend on; ``None`` when the whole history is needed."""
        _, scale, vol_target, _ = self._blend
        if scale != "none" or vol_target is not None:
            return None
        lookback, _, window = self._look
        need = [lookback]
        if "residual_momentum" in self._keys:
            need.append(window)
        if "value" in self._keys:
            years, ppy = self._value
            need.append(round(years * ppy) + max(1, round(0.5 * ppy)) + 1)
        return max(need)

    def _weights(self, ctx: Context, panel: dict[str, list[float | None]]) -> Weights:
        lookback, skip, window = self._look
        gross, scale, vol_target, max_leverage = self._blend
        ranked, aside = _split(panel, self._factors or ())
        keep = self._history()
        if keep is not None:
            ranked = {s: v[-keep:] for s, v in ranked.items()}
            aside = {s: v[-keep:] for s, v in aside.items()}
        scores: dict[str, dict[str, list[float | None]]] = {}
        for key in self._keys:
            if key == "momentum":
                scores[key] = momentum_scores(ranked, lookback, skip)
            elif key == "residual_momentum":
                scores[key] = residual_momentum_scores(
                    ranked, aside or None, window, lookback, skip
                )
            else:
                scores[key] = value_scores(ranked, *self._value)
        return multi_factor_blend(
            ranked,
            scores,
            self._coef,
            gross,
            scale,
            vol_target,
            annualisation=float(self._value[1]),
            max_leverage=max_leverage,
        )[-1]


class ValueMomentumLS(MultiFactorBlend):
    """Value and momentum everywhere (Asness, Moskowitz & Pedersen 2013): the 50/50 blend."""

    name = "value_momentum_ls"

    def __init__(
        self,
        lookback: int = 252,
        skip: int = 21,
        value_years: float = 5.0,
        periods_per_year: int = 252,
        weights: Sequence[float] = (0.5, 0.5),
        scale: Literal["none", "inverse_vol"] = "none",
        vol_target: float | None = None,
        max_leverage: float | None = None,
        gross: float = 1.0,
        rebalance_every: int = 21,
    ) -> None:
        """:class:`MultiFactorBlend` of the 5-year value measure and 12-1 momentum with weights
        ``(value, momentum)``; flat until ``value_years`` plus half a year of bars exist.
        """
        if isinstance(weights, str) or not isinstance(weights, Sequence) or len(weights) != 2:
            raise ValueError("weights must be a (value, momentum) pair")
        super().__init__(
            ("value", "momentum"),
            {"value": weights[0], "momentum": weights[1]},
            lookback,
            skip,
            value_years=value_years,
            periods_per_year=periods_per_year,
            scale=scale,
            vol_target=vol_target,
            max_leverage=max_leverage,
            gross=gross,
            rebalance_every=rebalance_every,
        )
        self._params = {
            "lookback": lookback,
            "skip": skip,
            "value_years": value_years,
            "periods_per_year": periods_per_year,
            "weights": list(weights),
            "scale": scale,
            "vol_target": vol_target,
            "max_leverage": max_leverage,
            "gross": gross,
            "rebalance_every": rebalance_every,
        }


class CarryStrategy(_FundStrategy):
    """Carry: long high-carry, short low-carry symbols from a supplied carry mapping or macro."""

    name = "carry"

    def __init__(
        self,
        carry: Mapping[str, float | Mapping[str, float]] | None = None,
        carry_macro: str | None = None,
        mode: Literal["rank", "sign"] = "rank",
        gross: float = 1.0,
        rebalance_every: int = 21,
    ) -> None:
        """``carry``: symbol -> constant carry, or symbol -> ``{"YYYY-MM-DD": carry}`` (latest
        value on or before the bar date); ``carry_macro``: macro series name with ``{symbol}``."""
        if (carry is None) == (carry_macro is None):
            raise ValueError("give exactly one of carry and carry_macro")
        if mode not in ("rank", "sign"):
            raise ValueError("mode must be 'rank' or 'sign'")
        _pos(gross, "gross")
        static: dict[str, float] = {}
        dated: dict[str, tuple[list[str], list[float]]] = {}
        if carry is not None:
            if not isinstance(carry, Mapping) or not carry:
                raise ValueError("carry must be a non-empty mapping")
            for symbol, value in carry.items():
                if isinstance(value, Mapping):
                    if not value:
                        raise ValueError(f"carry[{symbol!r}] must not be empty")
                    days = sorted(value)
                    for day in days:
                        if not (isinstance(day, str) and len(day) == 10):
                            raise ValueError(f"carry[{symbol!r}] keys must be YYYY-MM-DD strings")
                    dated[symbol] = ([str(d) for d in days], [_finite(value[d]) for d in days])
                else:
                    static[symbol] = _finite(value)
        if carry_macro is not None and "{symbol}" not in carry_macro:
            raise ValueError("carry_macro must contain '{symbol}'")
        super().__init__(
            rebalance_every,
            carry=None if carry is None else {k: _plain(v) for k, v in carry.items()},
            carry_macro=carry_macro,
            mode=mode,
            gross=gross,
        )
        self._static, self._dated, self._macro = static, dated, carry_macro
        self._mode: Literal["rank", "sign"] = mode
        self._gross = gross

    def _carry(self, ctx: Context, symbol: str) -> float | None:
        if self._macro is not None:
            value = ctx.macro(self._macro.format(symbol=symbol))
            return None if value is None else float(value)
        if symbol in self._static:
            return self._static[symbol]
        if symbol in self._dated:
            days, values = self._dated[symbol]
            i = bisect_right(days, ctx.now.date().isoformat())
            return values[i - 1] if i else None
        return None

    def _weights(self, ctx: Context, panel: dict[str, list[float | None]]) -> Weights:
        row = {s: [self._carry(ctx, s)] for s in panel}
        return carry_weights(row, self._mode, self._gross)[-1]


class RiskParityVolTarget(_FundStrategy):
    """Inverse-vol or equal-risk-contribution long book at a vol target with a leverage cap."""

    name = "risk_parity_vol_target"

    def __init__(
        self,
        window: int = 252,
        method: Literal["inverse_vol", "erc"] = "inverse_vol",
        target_vol: float = 0.10,
        max_leverage: float = 3.0,
        periods_per_year: float = 252.0,
        rebalance_every: int = 21,
    ) -> None:
        _int(window, "window", 3)
        if method not in ("inverse_vol", "erc"):
            raise ValueError("method must be 'inverse_vol' or 'erc'")
        _pos(target_vol, "target_vol")
        _pos(max_leverage, "max_leverage")
        _pos(periods_per_year, "periods_per_year")
        super().__init__(
            rebalance_every,
            window=window,
            method=method,
            target_vol=target_vol,
            max_leverage=max_leverage,
            periods_per_year=periods_per_year,
        )
        self._kw = (window, method, target_vol, max_leverage, periods_per_year)

    def _weights(self, ctx: Context, panel: dict[str, list[float | None]]) -> Weights:
        window = self._kw[0]
        tail = {s: v[-window:] for s, v in panel.items()}
        return rolling_risk_parity(tail, *self._kw)[-1]


def _finite(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError("carry values must be finite numbers")
    return float(value)


def _plain(value: object) -> object:
    return dict(value) if isinstance(value, Mapping) else value
