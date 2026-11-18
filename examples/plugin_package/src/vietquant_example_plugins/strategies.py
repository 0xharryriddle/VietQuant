"""A Donchian channel breakout strategy."""

from __future__ import annotations

from vietquant.backtest.strategy import Context, Strategy


class DonchianBreakout(Strategy):
    """Go long on a close above the prior N-bar high; exit below the prior M-bar low."""

    name = "donchian_breakout"

    def __init__(self, entry: int = 55, exit: int = 20, gross: float = 0.95) -> None:
        if not (isinstance(entry, int) and isinstance(exit, int) and 1 < exit < entry):
            raise ValueError("need integers with 1 < exit < entry")
        if not 0 < gross <= 1:
            raise ValueError("gross must be in (0, 1]")
        super().__init__(entry=entry, exit=exit, gross=gross)
        self._entry, self._exit, self._gross = entry, exit, gross
        self._long: set[str] = set()

    def on_start(self, ctx: Context) -> None:
        self._long = set()

    def on_bar(self, ctx: Context) -> None:
        weight = self._gross / len(ctx.symbols)
        for symbol in ctx.symbols:
            highs = ctx.history(symbol, self._entry + 1, "high")
            if len(highs) <= self._entry:
                continue
            close = ctx.history(symbol, 1)[-1]
            lows = ctx.history(symbol, self._exit + 1, "low")[:-1]
            if symbol not in self._long and close > max(highs[:-1]):
                ctx.order_target_percent(symbol, weight)
                self._long.add(symbol)
            elif symbol in self._long and close < min(lows):
                ctx.order_target_percent(symbol, 0.0)
                self._long.discard(symbol)
