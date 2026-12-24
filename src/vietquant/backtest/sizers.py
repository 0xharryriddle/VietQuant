"""Position sizers (backtrader style) for the bar engine.

A :class:`Sizer` answers one question: *how many shares* for a new position in ``symbol`` right
now.  It reads only the public :class:`~vietquant.backtest.strategy.Context` (equity, cash, the
last close, the history up to now), so it is causal, and it returns an unsigned quantity rounded
**down** to the instrument's lot (``Instrument.lot_size``; 100 on HOSE), 0 when the rule asks for
less than one lot.  ``Sizer.order`` sends the signed market (or limit) order.

Sizers: :class:`FixedSize`, :class:`PercentOfEquity`, :class:`AllIn` (cash), :class:`FixedRisk`
(a fraction of equity lost at the stop), :class:`KellyCapped` (Kelly fraction, scaled and capped)
and :class:`VolatilityTarget` (notional such that the position's annualised volatility is the
target).  ``max_fraction`` on any sizer caps the notional at that fraction of equity.  The fund
layer adds :class:`~vietquant.fund.sizing.EvidenceKelly` (Kelly on a Sharpe ratio shrunk for the
search that found it) and :class:`~vietquant.fund.sizing.DrawdownCushion` (any sizer scaled by the
Grossman-Zhou drawdown cushion), registered here by name and loaded on first use.

Names are resolved by :data:`sizers` (slot ``sizers`` of :mod:`vietquant.layers`): a
:class:`Sizer` subclass registered there, or installed under the entry-point group
``vietquant.sizers``, is accepted by :func:`sizer_from_spec` like a built-in.

Money is ``Decimal``; the volatility and Kelly estimates use floats and are converted at the end.
Futures: the notional of one contract is ``price * Instrument.multiplier``.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from vietquant.backtest.strategy import Context
from vietquant.plugins import Registry, lazy

__all__ = [
    "SIZERS",
    "AllIn",
    "FixedRisk",
    "FixedSize",
    "KellyCapped",
    "PercentOfEquity",
    "Sizer",
    "VolatilityTarget",
    "sizer_from_spec",
    "sizers",
]

_ZERO = Decimal(0)


def _dec(value: object, name: str) -> Decimal:
    if isinstance(value, bool):  # True would otherwise read as 1
        raise ValueError(f"{name} must be a Decimal, int or string, not a bool")
    if isinstance(value, float):
        raise ValueError(f"{name} must be a Decimal, int or string, not a float")
    try:
        out = Decimal(value) if not isinstance(value, Decimal) else value  # type: ignore[arg-type]
    except Exception:
        raise ValueError(f"{name} must be a number") from None
    if not out.is_finite():
        raise ValueError(f"{name} must be finite")
    return out


def _fraction(value: float, name: str, *, upper: float = 1.0, closed: bool = True) -> float:
    if not isinstance(value, int | float) or isinstance(value, bool) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    inside = 0 < value <= upper if closed else 0 < value < upper
    if not inside:
        raise ValueError(f"{name} must lie in (0, {upper}{']' if closed else ')'}")
    return float(value)


def _positive(value: float, name: str) -> float:
    if not (isinstance(value, int | float) and not isinstance(value, bool)):
        raise ValueError(f"{name} must be a number")
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"{name} must be positive and finite")
    return float(value)


def _direction(direction: int | str) -> int:
    if isinstance(direction, str):
        key = direction.lower()
        if key in ("long", "buy"):
            return 1
        if key in ("short", "sell"):
            return -1
        raise ValueError("direction must be 'long', 'short', 'buy', 'sell', 1 or -1")
    if direction in (1, -1):
        return int(direction)
    raise ValueError("direction must be 'long', 'short', 'buy', 'sell', 1 or -1")


class Sizer(ABC):
    """Base class: subclasses implement :meth:`notional` (cash to commit, in quote currency) or
    override :meth:`quantity` directly."""

    name = "sizer"
    max_fraction: float | None = None

    def _price(self, ctx: Context, symbol: str, price: Decimal | None) -> Decimal:
        px = price if price is not None else ctx.price(symbol)
        if px is None or px <= 0:
            raise ValueError(f"no price for {symbol}: cannot size")
        return px

    @abstractmethod
    def notional(self, ctx: Context, symbol: str, price: Decimal, stop: Decimal | None) -> Decimal:
        """Cash to commit to the position (not rounded to lots)."""

    def quantity(
        self,
        ctx: Context,
        symbol: str,
        *,
        price: Decimal | None = None,
        stop: Decimal | None = None,
    ) -> Decimal:
        """Unsigned shares, floored to lots.  ``price`` defaults to the last close; ``stop`` is the
        stop price (only :class:`FixedRisk` uses it)."""
        if symbol not in ctx.instruments:
            raise ValueError(f"unknown symbol {symbol!r}")
        instrument = ctx.instruments[symbol]
        px = self._price(ctx, symbol, price)
        cash = self.notional(ctx, symbol, px, stop)
        if self.max_fraction is not None:
            cash = min(cash, ctx.portfolio.equity * Decimal(str(self.max_fraction)))
        if cash <= 0:
            return _ZERO
        return instrument.round_quantity(cash / (px * instrument.multiplier))

    def order(
        self,
        ctx: Context,
        symbol: str,
        direction: int | str = 1,
        *,
        stop: Decimal | None = None,
        **order: object,
    ) -> int:
        """Size and submit: ``direction`` ``"long"``/``"short"`` (or 1/-1); ``order`` is passed to
        :meth:`Context.order` (``limit``, ``tag``, ...).  Returns the order id, 0 when the size
        is below one lot."""
        sign = _direction(direction)
        quantity = self.quantity(ctx, symbol, price=order.get("limit"), stop=stop)  # type: ignore[arg-type]
        if quantity <= 0:
            return 0
        return ctx.order(symbol, sign * quantity, **order)  # type: ignore[arg-type]


@dataclass(frozen=True, slots=True)
class FixedSize(Sizer):
    """The same ``size`` shares every time (rounded down to lots)."""

    size: Decimal = Decimal(100)
    max_fraction: float | None = None
    name = "fixed"

    def __post_init__(self) -> None:
        object.__setattr__(self, "size", _dec(self.size, "size"))
        if self.size <= 0:
            raise ValueError("size must be positive")
        if self.max_fraction is not None:
            _positive(self.max_fraction, "max_fraction")

    def notional(self, ctx: Context, symbol: str, price: Decimal, stop: Decimal | None) -> Decimal:
        return self.size * price * ctx.instruments[symbol].multiplier


@dataclass(frozen=True, slots=True)
class PercentOfEquity(Sizer):
    """``percent`` percent of the current equity (``percent=10`` commits 10%; above 100 means
    leverage)."""

    percent: float = 10.0
    max_fraction: float | None = None
    name = "percent"

    def __post_init__(self) -> None:
        _positive(self.percent, "percent")
        if self.max_fraction is not None:
            _positive(self.max_fraction, "max_fraction")

    def notional(self, ctx: Context, symbol: str, price: Decimal, stop: Decimal | None) -> Decimal:
        return ctx.portfolio.equity * Decimal(str(self.percent)) / 100


@dataclass(frozen=True, slots=True)
class AllIn(Sizer):
    """``fraction`` of the available cash (1.0 = all of it; fees are not reserved)."""

    fraction: float = 1.0
    max_fraction: float | None = None
    name = "all_in"

    def __post_init__(self) -> None:
        _fraction(self.fraction, "fraction")
        if self.max_fraction is not None:
            _positive(self.max_fraction, "max_fraction")

    def notional(self, ctx: Context, symbol: str, price: Decimal, stop: Decimal | None) -> Decimal:
        return max(_ZERO, ctx.portfolio.cash) * Decimal(str(self.fraction))


@dataclass(frozen=True, slots=True)
class FixedRisk(Sizer):
    """Lose ``risk`` (a fraction of equity) if the price moves from the entry to the stop.

    The stop distance is ``|price - stop|`` when :meth:`order` / :meth:`quantity` get ``stop``,
    else the fixed ``stop_distance`` (price units), else ``stop_pct`` of the price.  Shares =
    ``equity * risk / (distance * multiplier)``, floored to lots.  The notional is **not** capped
    by cash: a tight stop gives a big position; set ``max_fraction`` (for example 1) to cap it."""

    risk: float = 0.01
    stop_distance: Decimal | None = None
    stop_pct: float | None = None
    max_fraction: float | None = None
    name = "fixed_risk"

    def __post_init__(self) -> None:
        _fraction(self.risk, "risk")
        if self.stop_distance is not None:
            object.__setattr__(self, "stop_distance", _dec(self.stop_distance, "stop_distance"))
            if self.stop_distance <= 0:
                raise ValueError("stop_distance must be positive")
        if self.stop_pct is not None:
            _fraction(self.stop_pct, "stop_pct")
        if self.stop_distance is not None and self.stop_pct is not None:
            raise ValueError("give stop_distance or stop_pct, not both")
        if self.max_fraction is not None:
            _positive(self.max_fraction, "max_fraction")

    def distance(self, price: Decimal, stop: Decimal | None) -> Decimal:
        if stop is not None:
            found = abs(price - _dec(stop, "stop"))
        elif self.stop_distance is not None:
            found = self.stop_distance
        elif self.stop_pct is not None:
            found = price * Decimal(str(self.stop_pct))
        else:
            raise ValueError("FixedRisk needs a stop price, stop_distance or stop_pct")
        if found <= 0:
            raise ValueError("the stop distance must be positive")
        return found

    def notional(self, ctx: Context, symbol: str, price: Decimal, stop: Decimal | None) -> Decimal:
        distance = self.distance(price, stop)
        risk_cash = ctx.portfolio.equity * Decimal(str(self.risk))
        # shares = risk_cash / (distance * multiplier); notional = shares * price * multiplier
        return risk_cash * price / distance


@dataclass(frozen=True, slots=True)
class KellyCapped(Sizer):
    """Kelly fraction of equity, scaled by ``scale`` and capped at ``cap``.

    Give the bet as ``win_prob`` and ``payoff`` (win ``payoff`` per unit risked, lose one):
    ``f* = p - (1 - p) / payoff``; or as a continuous edge ``mu`` and ``variance`` per period:
    ``f* = mu / variance``.  A non-positive ``f*`` sizes to 0.  The size is
    ``min(cap, scale * f*)`` of equity (``scale=0.5`` is half Kelly).  The inputs are yours:
    estimation error in ``p``/``mu`` is what makes full Kelly dangerous."""

    win_prob: float | None = None
    payoff: float | None = None
    mu: float | None = None
    variance: float | None = None
    scale: float = 1.0
    cap: float = 0.25
    max_fraction: float | None = None
    name = "kelly"

    def __post_init__(self) -> None:
        discrete = self.win_prob is not None or self.payoff is not None
        continuous = self.mu is not None or self.variance is not None
        if discrete == continuous:
            raise ValueError("give win_prob and payoff, or mu and variance")
        if discrete:
            if self.win_prob is None or self.payoff is None:
                raise ValueError("win_prob and payoff go together")
            _fraction(self.win_prob, "win_prob", closed=False)
            _positive(self.payoff, "payoff")
        else:
            if self.mu is None or self.variance is None:
                raise ValueError("mu and variance go together")
            if not math.isfinite(self.mu):
                raise ValueError("mu must be finite")
            _positive(self.variance, "variance")
        _fraction(self.scale, "scale")
        _positive(self.cap, "cap")
        if self.max_fraction is not None:
            _positive(self.max_fraction, "max_fraction")

    @property
    def full_kelly(self) -> float:
        """The unscaled, uncapped Kelly fraction ``f*``."""
        if self.win_prob is not None:
            assert self.payoff is not None
            return self.win_prob - (1.0 - self.win_prob) / self.payoff
        assert self.mu is not None and self.variance is not None
        return self.mu / self.variance

    @property
    def fraction(self) -> float:
        """Fraction of equity actually committed."""
        return max(0.0, min(self.cap, self.scale * self.full_kelly))

    def notional(self, ctx: Context, symbol: str, price: Decimal, stop: Decimal | None) -> Decimal:
        return ctx.portfolio.equity * Decimal(str(self.fraction))


@dataclass(frozen=True, slots=True)
class VolatilityTarget(Sizer):
    """Notional such that the position's annualised volatility equals ``target``.

    Volatility is the sample standard deviation (ddof 1) of the last ``window`` simple close to
    close returns times ``sqrt(periods_per_year)``.  The weight is ``target / vol`` capped at
    ``max_leverage``; zero volatility gives the cap.  With fewer than ``window + 1`` closes the
    size is 0 (no estimate yet)."""

    target: float = 0.10
    window: int = 20
    periods_per_year: float = 252.0
    max_leverage: float = 1.0
    max_fraction: float | None = None
    name = "vol_target"

    def __post_init__(self) -> None:
        _positive(self.target, "target")
        if isinstance(self.window, bool) or not isinstance(self.window, int) or self.window < 2:
            raise ValueError("window must be an integer of at least 2")
        _positive(self.periods_per_year, "periods_per_year")
        _positive(self.max_leverage, "max_leverage")
        if self.max_fraction is not None:
            _positive(self.max_fraction, "max_fraction")

    def volatility(self, ctx: Context, symbol: str) -> float | None:
        """Annualised volatility estimate, or ``None`` without ``window + 1`` closes."""
        closes = [float(c) for c in ctx.history(symbol, self.window + 1)]
        if len(closes) < self.window + 1:
            return None
        rets = [b / a - 1.0 for a, b in zip(closes, closes[1:], strict=False)]
        mean = math.fsum(rets) / len(rets)
        var = math.fsum((r - mean) ** 2 for r in rets) / (len(rets) - 1)
        return math.sqrt(var * self.periods_per_year)

    def weight(self, ctx: Context, symbol: str) -> float:
        vol = self.volatility(ctx, symbol)
        if vol is None:
            return 0.0
        return self.max_leverage if vol <= 0 else min(self.max_leverage, self.target / vol)

    def notional(self, ctx: Context, symbol: str, price: Decimal, stop: Decimal | None) -> Decimal:
        return ctx.portfolio.equity * Decimal(str(self.weight(ctx, symbol)))


SIZERS: Mapping[str, type[Sizer]] = {
    "fixed": FixedSize,
    "percent": PercentOfEquity,
    "all_in": AllIn,
    "fixed_risk": FixedRisk,
    "kelly": KellyCapped,
    "vol_target": VolatilityTarget,
}

_FUND_SIZERS: Mapping[str, Any] = {
    "evidence_kelly": lazy("vietquant.fund.sizing:EvidenceKelly"),
    "drawdown_cushion": lazy("vietquant.fund.sizing:DrawdownCushion"),
}


def _is_sizer(value: object) -> bool:
    return isinstance(value, type) and issubclass(value, Sizer)


sizers: Registry[type[Sizer]] = Registry(
    "sizer",
    "vietquant.sizers",
    _is_sizer,
    "a Sizer subclass that implements notional(ctx, symbol, price, stop) -> Decimal and is "
    "built as cls(**params)",
    lambda: {**SIZERS, **_FUND_SIZERS},
    usage='sizer_from_spec(N) or sizer_from_spec({"name": N, **params})',
)


def sizer_from_spec(spec: Sizer | str | Mapping[str, object]) -> Sizer:
    """A sizer from an instance, a name (defaults) or ``{"name": ..., **params}`` (JSON form)."""
    if isinstance(spec, Sizer):
        return spec
    params: dict[str, object] = {}
    if isinstance(spec, str):
        name = spec
    elif isinstance(spec, Mapping) and "name" in spec:
        params = {k: v for k, v in spec.items() if k != "name"}
        name = str(spec["name"])
    else:
        raise ValueError("a sizer spec is a Sizer, a name or a mapping with a 'name'")
    if name not in sizers.known():
        raise ValueError(f"unknown sizer {name!r}; choose from {sizers.names()}")
    cls = sizers.get(name)
    try:
        return cls(**params)  # type: ignore[arg-type]
    except TypeError as exc:
        raise ValueError(f"invalid parameters for sizer {name}: {exc}") from None
