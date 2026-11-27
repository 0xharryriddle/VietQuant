"""The researcher's strategies, written the way a VietQuant user would write them.

They are ordinary :class:`~vietquant.backtest.strategy.Strategy` objects: decisions use the
causal :class:`~vietquant.backtest.strategy.Context` only, and orders go through its order
helpers.  The same objects run in the bar engine and (wrapped) in the runtime simulated venue.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable, Mapping
from decimal import Decimal

from vietquant.backtest.strategy import Context, Strategy
from vietquant.core.domain import Fill, Side, TimeInForce, from_ns
from vietquant.trapbench.worlds import bracket_levels


class NextBarRoundTrip(Strategy):
    """``same_bar``: buy when close > open, sell on the next bar."""

    name = "trapbench_next_bar"

    def __init__(self, symbol: str, weight: float = 0.95) -> None:
        super().__init__(symbol=symbol, weight=weight)
        self._symbol, self._weight = symbol, weight

    def on_bar(self, ctx: Context) -> None:
        held = ctx.portfolio.position(self._symbol).quantity
        if held > 0:
            ctx.order(self._symbol, -held)
        elif ctx.history(self._symbol, 1, "close")[0] > ctx.history(self._symbol, 1, "open")[0]:
            ctx.order_target_percent(self._symbol, self._weight)


class MonthlyRebalance(Strategy):
    """Rebalance to ``weights_fn(ctx)`` on the first bar of every calendar month.

    ``weights_fn`` returns ``{symbol: weight}`` or ``None`` to skip the month.
    """

    name = "trapbench_monthly"

    def __init__(
        self, weights_fn: Callable[[Context], Mapping[str, float] | None], label: str = ""
    ) -> None:
        super().__init__(label=label)
        self._fn = weights_fn
        self._month: tuple[int, int] | None = None

    def on_start(self, ctx: Context) -> None:
        self._month = None

    def on_bar(self, ctx: Context) -> None:
        day = from_ns(ctx.ts_ns)
        if (day.year, day.month) == self._month:
            return
        self._month = (day.year, day.month)
        weights = self._fn(ctx)
        if weights is not None:
            ctx.rebalance(weights)


class EventTrader(Strategy):
    """Per symbol: flat and ``signal`` -> buy (DAY order); held ``exit_age`` bars -> sell.

    ``signal`` is ``"ceiling"`` (the close is at the daily ceiling of the venue rules ``rules``)
    or ``"drop"`` (the close fell 2.5% or more).  A sell is sent on every bar until it executes,
    so a rejection (unsettled shares) or a lapse (locked floor) is retried the next bar.
    """

    name = "trapbench_event"

    def __init__(self, signal: str, exit_age: int, weight: float, rules: object = None) -> None:
        if signal not in ("ceiling", "drop"):
            raise ValueError("signal must be 'ceiling' or 'drop'")
        super().__init__(signal=signal, exit_age=exit_age, weight=weight)
        self._signal, self._exit_age, self._weight = signal, exit_age, Decimal(str(weight))
        self._rules = rules
        self._stamps: list[int] = []
        self._entry: dict[str, int] = {}

    def on_start(self, ctx: Context) -> None:
        self._stamps, self._entry = [], {}

    def on_fill(self, ctx: Context, fill: Fill) -> None:
        if fill.side is Side.BUY:
            self._entry.setdefault(fill.symbol, fill.ts_ns)

    def _hit(self, ctx: Context, symbol: str) -> bool:
        closes = ctx.history(symbol, 2)
        if len(closes) < 2:
            return False
        prev, cur = closes
        if self._signal == "drop":
            return cur <= prev * Decimal("0.975")
        limits = self._rules.limits(prev)  # type: ignore[attr-defined]
        return limits is not None and cur >= limits[1]

    def on_bar(self, ctx: Context) -> None:
        self._stamps.append(ctx.ts_ns)
        for symbol in ctx.symbols:
            held = ctx.portfolio.position(symbol).quantity
            if held > 0:
                entry = self._entry.get(symbol)
                age = len(self._stamps) - bisect_right(self._stamps, entry) if entry else 0
                if entry is not None and age >= self._exit_age:
                    ctx.order(symbol, -held, tif=TimeInForce.DAY)
                continue
            self._entry.pop(symbol, None)
            price = ctx.price(symbol)
            if price is not None and self._hit(ctx, symbol):
                ctx.order(symbol, ctx.portfolio.equity * self._weight / price, tif=TimeInForce.DAY)


class BracketCycler(Strategy):
    """Per symbol, while flat: buy ``weight`` of equity with a stop (and target) bracket.

    The levels come from the decision close through
    :func:`~vietquant.trapbench.worlds.bracket_levels`; the exits are the bracket's own reduce-only
    legs, released when the entry fills.  After the exit has filled the symbol is flat again and
    the cycle restarts.
    """

    name = "trapbench_bracket"

    def __init__(
        self,
        weight: float,
        stop_pct: str,
        target_pct: str | None,
        lot: str,
        tick_of: Callable[[Decimal], Decimal],
    ) -> None:
        super().__init__(weight=weight, stop_pct=stop_pct, target_pct=target_pct)
        self._weight = Decimal(str(weight))
        self._stop_pct = Decimal(stop_pct)
        self._target_pct = None if target_pct is None else Decimal(target_pct)
        self._lot, self._tick_of = Decimal(lot), tick_of

    def on_bar(self, ctx: Context) -> None:
        for symbol in ctx.symbols:
            price = ctx.price(symbol)
            if price is None or ctx.portfolio.position(symbol).quantity != 0:
                continue
            qty = (ctx.portfolio.equity * self._weight / price / self._lot).to_integral_value(
                rounding="ROUND_FLOOR"
            ) * self._lot
            if qty <= 0:
                continue
            stop, target = bracket_levels(price, self._stop_pct, self._target_pct, self._tick_of)
            ctx.bracket(symbol, qty, stop=stop, target=target)


class SmaHold(Strategy):
    """Hold while the 3-bar SMA of the close is rising; the average is precomputed from ``data``.

    ``centred=True`` is the leaky idiom (``rolling(3, center=True)`` over the whole sample, so
    the value at ``t`` contains the close of ``t + 1``); ``False`` averages the last bars only.
    """

    name = "trapbench_sma_hold"

    def __init__(
        self, closes: list[float], stamps: list[int], window: int, weight: float, centred: bool
    ) -> None:
        super().__init__(window=window, weight=weight, centred=centred)
        self._stamps = {ts: i for i, ts in enumerate(stamps)}
        self._weight = Decimal(str(weight))
        shift = window // 2 if centred else 0
        sma: list[float | None] = []
        for j in range(len(closes)):
            lo, hi = j + shift - window + 1, j + shift
            sma.append(None if lo < 0 or hi >= len(closes) else sum(closes[lo : hi + 1]) / window)
        self._rising = [
            j > 0 and sma[j] is not None and sma[j - 1] is not None and sma[j] > sma[j - 1]  # type: ignore[operator]
            for j in range(len(closes))
        ]

    def on_bar(self, ctx: Context) -> None:
        symbol = ctx.symbols[0]
        held = ctx.portfolio.position(symbol).quantity
        rising = self._rising[self._stamps[ctx.ts_ns]]
        if held > 0 and not rising:
            ctx.order(symbol, -held)
        elif held == 0 and rising:
            ctx.order_target_percent(symbol, float(self._weight))


class LeveragedHold(Strategy):
    """Buy ``weight`` x equity on the first bar (a margin loan when above 1) and hold."""

    name = "trapbench_leveraged_hold"

    def __init__(self, symbol: str, weight: float) -> None:
        super().__init__(symbol=symbol, weight=weight)
        self._symbol, self._weight, self._done = symbol, weight, False

    def on_start(self, ctx: Context) -> None:
        self._done = False

    def on_bar(self, ctx: Context) -> None:
        if not self._done:
            self._done = True
            ctx.order_target_percent(self._symbol, self._weight)
