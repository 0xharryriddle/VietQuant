"""Strategy API and reference strategies.

A :class:`Context` is the only window a strategy has on the world.  It is built by
the engine for one timestamp and exposes bars with ``ts_ns <= ctx.ts_ns`` only, so
point-in-time correctness holds by construction.  Orders submitted through it
execute no earlier than the next bar.

Target helpers size from the *current position* and the last close; pending orders
are not netted.  Built-in strategies therefore trade on a schedule or on signal
changes rather than on every bar.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from decimal import Context as DecimalContext
from decimal import Decimal, Inexact, getcontext
from typing import TYPE_CHECKING, ClassVar, Protocol

from vietquant.backtest.portfolio import Portfolio
from vietquant.core.domain import Fill, Instrument, Order, OrderType, Side, TimeInForce
from vietquant.data.bars import MarketData

if TYPE_CHECKING:
    from datetime import date

    from vietquant.data.universe import Universe


class OrderSink(Protocol):
    """Order channel implemented by the engine."""

    def submit(
        self,
        symbol: str,
        side: Side,
        quantity: Decimal,
        limit_price: Decimal | None,
        tif: TimeInForce,
        tag: str,
        order_type: OrderType = OrderType.MARKET,
    ) -> int: ...

    def cancel(self, order_id: int) -> bool: ...

    def open_orders(self, symbol: str | None) -> tuple[Order, ...]: ...

    def record(self, ts_ns: int, values: Mapping[str, float]) -> None: ...


_ORDER_TYPE_NAMES = {
    "market": OrderType.MARKET,
    "limit": OrderType.LIMIT,
    "at_open": OrderType.AT_OPEN,
    "ato": OrderType.AT_OPEN,
    "moo": OrderType.AT_OPEN,
    "at_close": OrderType.AT_CLOSE,
    "atc": OrderType.AT_CLOSE,
    "moc": OrderType.AT_CLOSE,
}


def _order_type(value: OrderType | str) -> OrderType:
    if isinstance(value, OrderType):
        return value
    try:
        return _ORDER_TYPE_NAMES[str(value).lower()]
    except KeyError:
        raise ValueError(
            f"unknown order type {value!r}; use one of {sorted(_ORDER_TYPE_NAMES)}"
        ) from None


class Context:
    """Point-in-time view for one timestamp plus order entry."""

    __slots__ = ("_data", "_sink", "instruments", "portfolio", "ts_ns")

    def __init__(
        self,
        ts_ns: int,
        data: MarketData,
        instruments: Mapping[str, Instrument],
        portfolio: Portfolio,
        sink: OrderSink,
    ) -> None:
        self.ts_ns = ts_ns
        self.instruments = instruments
        self.portfolio = portfolio
        self._data = data
        self._sink = sink

    @property
    def symbols(self) -> tuple[str, ...]:
        return self._data.symbols

    def history(self, symbol: str, n: int, field: str = "close") -> list[Decimal]:
        """Up to ``n`` latest ``field`` values, the current bar included."""
        return self._data.history(symbol, self.ts_ns, n, field)

    def view(
        self, symbol: str, field: str = "close", n: int | None = None
    ) -> tuple[list[Decimal], int]:
        """``(column, hi)`` without copying: ``column[:hi]`` are the values up to now, the current
        bar included.  The list is shared with the data and must not be modified.  Use it for
        running statistics that update in O(1) per bar instead of re-slicing :meth:`history`.

        ``n`` is the number of trailing values the caller will read.  Backtest data returns the
        same full column on every call, so indices stay valid from bar to bar; a data source that
        keeps only a sliding window (the live runtime) returns a fresh list of the last ``n``
        values instead, so callers must not assume that the list object or its length persists."""
        view = getattr(self._data, "view", None)
        if view is not None:
            return view(symbol, self.ts_ns, field)
        column = self._data.history(symbol, self.ts_ns, 1 << 31 if n is None else n, field)
        return column, len(column)

    def price(self, symbol: str) -> Decimal | None:
        """Last close at or before now, or ``None`` if the symbol has no bar yet."""
        bar = self._data.last_bar(symbol, self.ts_ns)
        return bar.close if bar else None

    def order(
        self,
        symbol: str,
        quantity: Decimal,
        *,
        limit: Decimal | None = None,
        tif: TimeInForce = TimeInForce.GTC,
        tag: str = "",
        type: OrderType | str | None = None,
    ) -> int:
        """Submit a signed order (``quantity > 0`` buys).  Returns the order id, or 0 if the
        quantity rounds to zero lots and nothing was submitted.

        ``type`` selects ``"market"``/``"limit"`` (inferred from ``limit`` when omitted) or an
        auction order: ``"ATO"``/``"MOO"``/``"at_open"`` fills at the open of the first eligible
        bar of a session and ``"ATC"``/``"MOC"``/``"at_close"`` at the close of the last one.
        Auction orders carry no ``limit``."""
        instrument = self._instrument(symbol)
        kind = None if type is None else _order_type(type)
        if kind in (OrderType.AT_OPEN, OrderType.AT_CLOSE) and limit is not None:
            raise ValueError(f"{kind.value} orders must not carry a limit price")
        if kind is OrderType.LIMIT and limit is None:
            raise ValueError("limit orders require a limit price")
        if kind is OrderType.MARKET and limit is not None:
            raise ValueError("market orders must not carry a limit price")
        rounded = instrument.round_quantity(quantity)
        if rounded == 0:
            return 0
        side = Side.BUY if rounded > 0 else Side.SELL
        price = None if limit is None else instrument.round_price(limit, side)
        if kind is None:
            kind = OrderType.MARKET if price is None else OrderType.LIMIT
        return self._sink.submit(symbol, side, abs(rounded), price, tif, tag, kind)

    def order_target_quantity(self, symbol: str, target: Decimal) -> int:
        instrument = self._instrument(symbol)
        return self.order(symbol, instrument.round_quantity(target) - self._held(symbol))

    def order_target_value(self, symbol: str, value: Decimal) -> int:
        """Target signed notional at the last close; 0 if the symbol has no price yet."""
        price = self.price(symbol)
        if price is None:
            return 0
        target = value / (price * self._instrument(symbol).multiplier)
        return self.order_target_quantity(symbol, target)

    def order_target_percent(self, symbol: str, percent: float) -> int:
        """Target signed fraction of current equity."""
        return self.order_target_value(symbol, self.portfolio.equity * Decimal(str(percent)))

    def rebalance(self, weights: Mapping[str, float]) -> list[int]:
        """Move to target equity fractions; held symbols missing from ``weights`` are closed.

        Symbols without a price yet are skipped.  Returns the ids of submitted orders."""
        for symbol, weight in weights.items():
            self._instrument(symbol)
            if not math.isfinite(weight):
                raise ValueError("weights must be finite")
        targets = {p.symbol: 0.0 for p in self.portfolio.positions} | dict(weights)
        ids = (self.order_target_percent(s, w) for s, w in sorted(targets.items()))
        return [order_id for order_id in ids if order_id]

    def cancel(self, order_id: int) -> bool:
        return self._sink.cancel(order_id)

    def open_orders(self, symbol: str | None = None) -> tuple[Order, ...]:
        return self._sink.open_orders(symbol)

    def is_listed(self, symbol: str) -> bool:
        """Whether ``symbol`` is listed today (the venue date of its rules, else UTC).

        Needs ``BacktestConfig.universe``; raises ``RuntimeError`` without one."""
        universe, day = self._universe(symbol)
        return universe.is_listed(symbol, day)

    def listed(self, market: str | None = None) -> tuple[str, ...]:
        """Symbols listed today (optionally only on ``market``), sorted."""
        universe, day = self._universe(None)
        return universe.listed(day, market)

    def members(self, index: str) -> tuple[str, ...]:
        """Members of ``index`` today, sorted (point in time, so delisted names are included
        while they were members)."""
        universe, day = self._universe(None)
        return universe.members(index, day)

    def _universe(self, symbol: str | None) -> tuple[Universe, date]:
        at = getattr(self._sink, "universe_at", None)
        found = None if at is None else at(self.ts_ns, symbol)
        if found is None:
            raise RuntimeError(
                "this run has no universe: set BacktestConfig.universe to use "
                "is_listed(), listed() and members()"
            )
        return found

    def record(self, **values: float) -> None:
        """Attach named float series points to this timestamp."""
        if not all(math.isfinite(v) for v in values.values()):
            raise ValueError("recorded values must be finite")
        self._sink.record(self.ts_ns, values)

    def _instrument(self, symbol: str) -> Instrument:
        try:
            return self.instruments[symbol]
        except KeyError:
            raise ValueError(f"unknown symbol {symbol!r}") from None

    def _held(self, symbol: str) -> Decimal:
        return self.portfolio.position(symbol).quantity


class Strategy(ABC):
    """Base class; ``params`` reports the validated constructor arguments."""

    name: ClassVar[str] = "strategy"

    def __init__(self, **params: object) -> None:
        self._params = params

    @property
    def params(self) -> dict[str, object]:
        return dict(self._params)

    def on_start(self, ctx: Context) -> None:  # noqa: B027
        """Called once before the first bar; resets any per-run state."""

    @abstractmethod
    def on_bar(self, ctx: Context) -> None:
        """Called after each bar closes and the portfolio is marked."""

    def on_fill(self, ctx: Context, fill: Fill) -> None:  # noqa: B027
        """Called when an order of this strategy executes."""

    def on_end(self, ctx: Context) -> None:  # noqa: B027
        """Called once after the last bar."""


def _check_gross(gross: float) -> None:
    if not (math.isfinite(gross) and gross > 0):
        raise ValueError("gross must be positive and finite")


def _check_positive_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _resolve(ctx: Context, symbols: Sequence[str] | None) -> tuple[str, ...]:
    chosen = tuple(symbols) if symbols is not None else ctx.symbols
    unknown = sorted(set(chosen) - set(ctx.symbols))
    if unknown:
        raise ValueError(f"unknown symbols: {', '.join(unknown)}")
    return chosen


def _mean(values: Sequence[Decimal]) -> Decimal:
    return sum(values, Decimal(0)) / len(values)


class _RunningSum:
    """Sum of the last ``window`` values of each symbol's column, updated in O(1) per bar.

    The sums are exact: every update runs under a context that traps rounding, so a value is
    only returned when it equals the left-to-right ``sum()`` of the window (all values are
    positive, so that sum is exact whenever the final value fits the context's precision).  When
    an update would round, ``get`` returns ``None`` for that symbol from then on and the caller
    uses the direct formula, which keeps results identical to recomputing every bar."""

    __slots__ = ("_add", "_state", "_sub", "_window")

    def __init__(self, window: int) -> None:
        current = getcontext()
        exact = DecimalContext(
            prec=current.prec,
            rounding=current.rounding,
            Emin=current.Emin,
            Emax=current.Emax,
            traps=[Inexact],
        )
        self._add, self._sub = exact.add, exact.subtract
        self._window = window
        self._state: dict[str, tuple[int, Decimal, list[Decimal]] | None] = {}

    def get(self, symbol: str, column: list[Decimal], hi: int) -> Decimal | None:
        """Sum of ``column[hi - window : hi]`` (needs ``hi >= window``), or ``None``."""
        window, add = self._window, self._add
        state = self._state.get(symbol, ())
        if state is None:
            return None
        try:
            if state and state[2] is column and state[0] <= hi:
                start, total, _ = state
                for i in range(start, hi):
                    total = add(self._sub(total, column[i - window]), column[i])
            else:
                total = Decimal(0)
                for value in column[hi - window : hi]:
                    total = add(total, value)
        except Inexact:
            self._state[symbol] = None
            return None
        self._state[symbol] = (hi, total, column)
        return total


class _Series:
    """Per-symbol ``convert(value)`` of a column, extended by one conversion per new bar."""

    __slots__ = ("_convert", "_values")

    def __init__(self, convert: Callable[[Decimal], float]) -> None:
        self._convert = convert
        self._values: dict[str, tuple[list[Decimal], list[float]]] = {}

    def upto(self, symbol: str, column: list[Decimal], hi: int) -> list[float]:
        """Converted values; at least the first ``hi`` entries are valid."""
        cached = self._values.get(symbol)
        if (
            cached is None or cached[0] is not column
        ):  # first use, or a provider with no stable column
            cached = self._values[symbol] = (column, [])
        values = cached[1]
        convert = self._convert
        for i in range(len(values), hi):
            values.append(convert(column[i]))
        return values


class BuyAndHold(Strategy):
    """Invest ``gross`` of equity once, split by relative ``weights`` (equal by default)."""

    name = "buy_and_hold"

    def __init__(self, weights: Mapping[str, float] | None = None, gross: float = 0.95) -> None:
        _check_gross(gross)
        if weights is not None and (
            not weights or not all(math.isfinite(w) and w > 0 for w in weights.values())
        ):
            raise ValueError("weights must be nonempty with positive finite values")
        super().__init__(weights=dict(weights) if weights else None, gross=gross)
        self._weights = dict(weights) if weights else None
        self._gross = gross
        self._targets: dict[str, float] = {}

    def on_start(self, ctx: Context) -> None:  # noqa: B027
        symbols = _resolve(ctx, self._weights.keys() if self._weights else None)
        raw = self._weights or dict.fromkeys(symbols, 1.0)
        total = sum(raw.values())
        self._targets = {s: self._gross * w / total for s, w in raw.items()}

    def on_bar(self, ctx: Context) -> None:
        for symbol in sorted(self._targets):
            if ctx.price(symbol) is not None:
                ctx.order_target_percent(symbol, self._targets.pop(symbol))


class SmaCrossover(Strategy):
    """Long while the fast SMA exceeds the slow SMA, otherwise flat; equal capital per symbol."""

    name = "sma_crossover"

    def __init__(
        self,
        fast: int = 20,
        slow: int = 50,
        symbols: Sequence[str] | None = None,
        gross: float = 0.95,
    ) -> None:
        _check_positive_int(fast, "fast")
        _check_positive_int(slow, "slow")
        _check_gross(gross)
        if fast >= slow:
            raise ValueError("fast must be smaller than slow")
        super().__init__(
            fast=fast, slow=slow, symbols=None if symbols is None else list(symbols), gross=gross
        )
        self._fast, self._slow, self._gross = fast, slow, gross
        self._selection = None if symbols is None else tuple(symbols)
        self._universe: tuple[str, ...] = ()
        self._long: set[str] = set()
        self._fast_sums = _RunningSum(fast)
        self._slow_sums = _RunningSum(slow)

    def on_start(self, ctx: Context) -> None:  # noqa: B027
        self._universe = _resolve(ctx, self._selection)
        self._long = set()
        self._fast_sums = _RunningSum(self._fast)
        self._slow_sums = _RunningSum(self._slow)

    def on_bar(self, ctx: Context) -> None:
        fast, slow = self._fast, self._slow
        for symbol in self._universe:
            closes, hi = ctx.view(symbol, n=self._slow)
            if hi < slow:
                continue
            fast_sum = self._fast_sums.get(symbol, closes, hi)
            slow_sum = self._slow_sums.get(symbol, closes, hi)
            if fast_sum is None or slow_sum is None:  # a sum that needs rounding: direct formula
                want_long = _mean(closes[hi - fast : hi]) > _mean(closes[hi - slow : hi])
            else:
                want_long = fast_sum / fast > slow_sum / slow
            if want_long == (symbol in self._long):
                continue
            weight = self._gross / len(self._universe) if want_long else 0.0
            ctx.order_target_percent(symbol, weight)
            (self._long.add if want_long else self._long.discard)(symbol)


class _Periodic(Strategy):
    """Rebalance every ``rebalance_every`` bars, first as soon as weights are computable."""

    def __init__(self, rebalance_every: int, **params: object) -> None:
        _check_positive_int(rebalance_every, "rebalance_every")
        super().__init__(rebalance_every=rebalance_every, **params)
        self._every = rebalance_every
        self._since: int | None = None

    def on_start(self, ctx: Context) -> None:  # noqa: B027
        self._since = None

    def on_bar(self, ctx: Context) -> None:
        if self._since is not None:
            self._since += 1
            if self._since < self._every:
                return
        weights = self._weights(ctx)
        if weights is not None:
            ctx.rebalance(weights)
            self._since = 0

    @abstractmethod
    def _weights(self, ctx: Context) -> dict[str, float] | None:
        """Target weights, or ``None`` while history is insufficient."""


class CrossSectionalMomentum(_Periodic):
    """Long the ``top`` and optionally short the ``bottom`` symbols by past return.

    Score = close[t - skip] / close[t - lookback] - 1.  With ``bottom > 0`` the book is
    dollar-neutral: ``gross / 2`` long and ``gross / 2`` short, equally weighted per leg.
    """

    name = "xs_momentum"

    def __init__(
        self,
        lookback: int = 126,
        skip: int = 21,
        top: int = 3,
        bottom: int = 0,
        rebalance_every: int = 21,
        gross: float = 0.95,
    ) -> None:
        _check_positive_int(lookback, "lookback")
        _check_positive_int(top, "top")
        _check_gross(gross)
        if not (isinstance(skip, int) and 0 <= skip < lookback):
            raise ValueError("skip must satisfy 0 <= skip < lookback")
        if not (isinstance(bottom, int) and bottom >= 0):
            raise ValueError("bottom must be a nonnegative integer")
        super().__init__(
            rebalance_every, lookback=lookback, skip=skip, top=top, bottom=bottom, gross=gross
        )
        self._lookback, self._skip, self._top, self._bottom = lookback, skip, top, bottom
        self._gross = gross

    def _weights(self, ctx: Context) -> dict[str, float] | None:
        scores = {}
        for symbol in ctx.symbols:
            closes, hi = ctx.view(symbol, n=self._lookback + 1)
            if hi >= self._lookback + 1:
                scores[symbol] = (
                    float(closes[hi - 1 - self._skip] / closes[hi - 1 - self._lookback]) - 1.0
                )
        if len(scores) < self._top + self._bottom:
            return None
        ranked = sorted(scores, key=lambda s: (scores[s], s))
        leg = self._gross / 2 if self._bottom else self._gross
        weights = {s: leg / self._top for s in ranked[-self._top :]}
        if self._bottom:
            weights |= {s: -leg / self._bottom for s in ranked[: self._bottom]}
        return weights


class ZScoreMeanReversion(Strategy):
    """Fade z-score extremes: long at z <= -entry, short at z >= entry, flat at |z| <= exit."""

    name = "zscore_reversion"

    def __init__(
        self,
        window: int = 20,
        entry: float = 2.0,
        exit: float = 0.5,
        symbols: Sequence[str] | None = None,
        gross: float = 0.95,
        long_only: bool = False,
    ) -> None:
        _check_positive_int(window, "window")
        _check_gross(gross)
        if window < 2:
            raise ValueError("window must be at least 2")
        if not (math.isfinite(entry) and math.isfinite(exit) and entry > exit >= 0):
            raise ValueError("require entry > exit >= 0")
        super().__init__(
            window=window,
            entry=entry,
            exit=exit,
            symbols=None if symbols is None else list(symbols),
            gross=gross,
            long_only=long_only,
        )
        self._window, self._entry, self._exit = window, entry, exit
        self._gross, self._long_only = gross, long_only
        self._selection = None if symbols is None else tuple(symbols)
        self._universe: tuple[str, ...] = ()
        self._state: dict[str, int] = {}
        self._floats = _Series(float)

    def on_start(self, ctx: Context) -> None:  # noqa: B027
        self._universe = _resolve(ctx, self._selection)
        self._state = {}
        self._floats = _Series(float)

    def on_bar(self, ctx: Context) -> None:
        for symbol in self._universe:
            z = self._zscore(ctx, symbol)
            if z is None:
                continue
            held = self._state.get(symbol, 0)
            target = self._next_state(held, z)
            if target != held:
                self._state[symbol] = target
                ctx.order_target_percent(symbol, target * self._gross / len(self._universe))

    def _zscore(self, ctx: Context, symbol: str) -> float | None:
        closes, hi = ctx.view(symbol, n=self._window)
        if hi < self._window:
            return None
        values = self._floats.upto(symbol, closes, hi)[hi - self._window : hi]
        mean = math.fsum(values) / len(values)
        variance = math.fsum((v - mean) ** 2 for v in values) / (len(values) - 1)
        return (values[-1] - mean) / math.sqrt(variance) if variance > 0 else None

    def _next_state(self, held: int, z: float) -> int:
        if z <= -self._entry:
            return 1
        if z >= self._entry and not self._long_only:
            return -1
        return 0 if abs(z) <= self._exit else held


class InverseVolatility(_Periodic):
    """Weights proportional to inverse realized volatility of log returns, summing to ``gross``."""

    name = "inverse_volatility"

    def __init__(self, window: int = 60, rebalance_every: int = 21, gross: float = 0.95) -> None:
        _check_positive_int(window, "window")
        _check_gross(gross)
        if window < 2:
            raise ValueError("window must be at least 2")
        super().__init__(rebalance_every, window=window, gross=gross)
        self._window, self._gross = window, gross
        self._logs = _Series(lambda close: math.log(float(close)))

    def on_start(self, ctx: Context) -> None:
        super().on_start(ctx)
        self._logs = _Series(lambda close: math.log(float(close)))

    def _weights(self, ctx: Context) -> dict[str, float] | None:
        inverse = {}
        for symbol in ctx.symbols:
            closes, hi = ctx.view(symbol, n=self._window + 1)
            if hi < self._window + 1:
                continue
            logs = self._logs.upto(symbol, closes, hi)[hi - self._window - 1 : hi]
            returns = [b - a for a, b in zip(logs, logs[1:], strict=False)]
            mean = math.fsum(returns) / len(returns)
            variance = math.fsum((r - mean) ** 2 for r in returns) / (len(returns) - 1)
            if variance > 0:
                inverse[symbol] = 1.0 / math.sqrt(variance)
        if not inverse:
            return None
        total = sum(inverse.values())
        return {s: self._gross * v / total for s, v in inverse.items()}


STRATEGIES: dict[str, type[Strategy]] = {
    cls.name: cls
    for cls in (
        BuyAndHold,
        SmaCrossover,
        CrossSectionalMomentum,
        ZScoreMeanReversion,
        InverseVolatility,
    )
}


def build_strategy(name: str, params: Mapping[str, object]) -> Strategy:
    """Instantiate a built-in or plugin strategy (see :mod:`vietquant.plugins`).

    Unknown names, failed plugin loads and invalid parameters raise ``ValueError``.
    """
    from vietquant.plugins import strategies

    cls = strategies.get(name)
    try:
        return cls(**params)
    except TypeError as exc:
        raise ValueError(f"invalid parameters for {name}: {exc}") from None
