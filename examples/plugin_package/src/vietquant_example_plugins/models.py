"""Example cost and slippage models (factories receive the config's ``params``)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal

from vietquant.backtest.execution import FixedBpsSlippage
from vietquant.core.domain import Instrument, Side

_BPS = Decimal(10_000)


@dataclass(frozen=True, slots=True)
class TieredCommission:
    """Commission in bps that drops once a fill's notional crosses ``threshold``."""

    small_bps: Decimal
    large_bps: Decimal
    threshold: Decimal

    def fee(self, instrument: Instrument, side: Side, quantity: Decimal, price: Decimal) -> Decimal:
        notional = instrument.notional(price, quantity)
        bps = self.large_bps if notional >= self.threshold else self.small_bps
        return notional * bps / _BPS


def tiered_commission(params: Mapping[str, object]) -> TieredCommission:
    """``{"small_bps": "10", "large_bps": "5", "threshold": "100000"}``."""
    values = {
        key: Decimal(str(params.get(key, default)))
        for key, default in (("small_bps", "10"), ("large_bps", "5"), ("threshold", "100000"))
    }
    if any(not value.is_finite() or value < 0 for value in values.values()):
        raise ValueError("tiered commission values must be finite and nonnegative")
    return TieredCommission(**values)


def half_spread(params: Mapping[str, object]) -> FixedBpsSlippage:
    """Pay half of a quoted spread: ``{"spread_bps": "8"}`` costs 4 bps per fill."""
    spread = Decimal(str(params.get("spread_bps", "8")))
    if not spread.is_finite() or spread < 0:
        raise ValueError("spread_bps must be finite and nonnegative")
    return FixedBpsSlippage(spread / 2)
