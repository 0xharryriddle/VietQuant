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
:mod:`vietquant.fund.signals`.  Declared single-currency: all instruments must be quoted in the
account currency.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from typing import Literal

from vietquant.backtest.strategy import Context, Strategy
from vietquant.fund.signals import (
    Weights,
    carry_weights,
    cross_sectional_momentum,
    rolling_risk_parity,
    trend_weights,
    tsmom_weights,
)

__all__ = [
    "CarryStrategy",
    "CrossSectionalMomentumLS",
    "RiskParityVolTarget",
    "TimeSeriesMomentum",
    "TrendFollowing",
]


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

    def on_start(self, ctx: Context) -> None:  # noqa: B027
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


class CrossSectionalMomentumLS(_FundStrategy):
    """Dollar-neutral 12-1 cross-sectional momentum with rank-centred weights."""

    name = "xs_momentum_ls"

    def __init__(
        self,
        lookback: int = 252,
        skip: int = 21,
        gross: float = 1.0,
        rebalance_every: int = 21,
    ) -> None:
        _int(lookback, "lookback")
        _int(skip, "skip", 0)
        if skip >= lookback:
            raise ValueError("skip must be smaller than lookback")
        _pos(gross, "gross")
        super().__init__(rebalance_every, lookback=lookback, skip=skip, gross=gross)
        self._kw = (lookback, skip, gross)

    def _weights(self, ctx: Context, panel: dict[str, list[float | None]]) -> Weights:
        return cross_sectional_momentum(panel, *self._kw)[-1]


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
        self._mode, self._gross = mode, gross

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
