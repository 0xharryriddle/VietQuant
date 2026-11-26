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
