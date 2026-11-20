"""Tutorial 9 strategy: buy the closing auction after a dip, sell at the next opening auction."""

from decimal import Decimal

import vietquant as vq


class AtcDip(vq.Strategy):
    """Buy a symbol at the ATC after its close drops more than ``dip`` below the close
    ``lookback`` bars earlier, and try to sell it at the next ATO. A sell that the venue
    rejects is simply sent again on the next bar."""

    name = "atc_dip"

    def __init__(self, lookback: int = 5, dip: float = 0.04, weight: float = 0.25) -> None:
        if lookback < 2 or not 0 < dip < 1 or not 0 < weight <= 0.5:
            raise ValueError("need lookback >= 2, 0 < dip < 1 and 0 < weight <= 0.5")
        super().__init__(lookback=lookback, dip=dip, weight=weight)
        self.lookback, self.dip, self.weight = lookback, dip, weight

    def on_bar(self, ctx: vq.Context) -> None:
        for symbol in ctx.symbols:
            closes = ctx.history(symbol, self.lookback + 1)
            if len(closes) <= self.lookback or ctx.open_orders(symbol):
                continue
            held = ctx.portfolio.position(symbol).quantity
            if held > 0:
                ctx.order(symbol, -held, type="ATO")
            elif closes[-1] <= closes[0] * Decimal(1 - self.dip):
                shares = ctx.portfolio.equity * Decimal(self.weight) / closes[-1]
                ctx.order(symbol, shares, type="ATC")  # rounded down to whole 100-share lots
