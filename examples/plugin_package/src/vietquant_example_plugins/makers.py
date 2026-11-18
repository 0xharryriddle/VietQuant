"""A linear inventory-skew market maker for the order-book simulator."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from vietquant.core.domain import Instrument
from vietquant.market.flow import FlowParams, Quote


@dataclass(frozen=True, slots=True)
class InventorySkewMaker:
    """Quote ``half_spread`` around mid, shifted against inventory by ``skew`` per unit."""

    half_spread: float
    skew: float
    order_size: float
    max_inventory: float
    refresh_s: float = 0.5
    name: str = "inventory-skew"

    def quote(self, now_s: float, inventory: float, mid: float) -> Quote:
        center = mid - self.skew * inventory
        room_buy = max(0.0, self.max_inventory - inventory)
        room_sell = max(0.0, self.max_inventory + inventory)
        return Quote(
            bid=center - self.half_spread if room_buy > 0 else None,
            ask=center + self.half_spread if room_sell > 0 else None,
            bid_size=min(self.order_size, room_buy),
            ask_size=min(self.order_size, room_sell),
        )


def inventory_skew(
    params: Mapping[str, object], *, instrument: Instrument, flow: FlowParams
) -> InventorySkewMaker:
    """Spread and skew are given in ticks; defaults suit the demo book."""
    tick = float(instrument.tick_size)
    ticks = {
        key: float(params.get(key, default))
        for key, default in (("half_spread_ticks", 2.0), ("skew_ticks", 0.1))
    }
    size = float(params.get("order_size", 5.0))
    limit = float(params.get("max_inventory", 50.0))
    if min(*ticks.values(), size, limit) <= 0:
        raise ValueError("maker parameters must be positive")
    return InventorySkewMaker(
        half_spread=ticks["half_spread_ticks"] * tick,
        skew=ticks["skew_ticks"] * tick,
        order_size=size,
        max_inventory=limit,
    )
